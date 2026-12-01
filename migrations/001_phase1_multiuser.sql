-- SOUND DIGGER BEAT - Fase 1: base multiusuario
-- Esta migración es aditiva y no debe ejecutarse sin backup de Supabase.
-- No renombra ni recrea tracks: conserva los embeddings existentes.
-- Aplicar primero en un entorno de prueba y revisar antes de exigir user_id NOT NULL.

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- Catálogo actual: se conserva la tabla tracks para no romper todavía
-- las consultas INSERT/ON CONFLICT del backend existente.
-- Esta vista ofrece el nombre futuro para lecturas y migración gradual.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_class
        WHERE relname = 'tracks_catalog'
          AND relnamespace = 'public'::regnamespace
    ) THEN
        EXECUTE 'CREATE VIEW public.tracks_catalog AS SELECT * FROM public.tracks';
    END IF;
END $$;

-- Perfil mínimo asociado al usuario autenticado de Supabase.
CREATE TABLE IF NOT EXISTS public.profiles (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    display_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Archivos propios del usuario. El audio original debe vivir en Storage;
-- aquí solo guardamos metadatos, estado y referencia al objeto.
CREATE TABLE IF NOT EXISTS public.user_uploads (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    original_filename TEXT NOT NULL,
    storage_path TEXT,
    mime_type TEXT,
    size_bytes BIGINT,
    duration_sec INTEGER,
    bpm NUMERIC(5,2),
    musical_key VARCHAR(10),
    energy_score NUMERIC(4,3),
    embedding vector(512),
    analysis_status VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (analysis_status IN ('pending', 'processing', 'ready', 'failed')),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS user_uploads_user_id_idx
    ON public.user_uploads (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS user_uploads_embedding_hnsw_idx
    ON public.user_uploads USING hnsw (embedding vector_cosine_ops);

-- Historial privado. No guardar audio aquí; solo referencia y resultado resumido.
CREATE TABLE IF NOT EXISTS public.user_search_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    source_type VARCHAR(20) NOT NULL
        CHECK (source_type IN ('upload', 'mic_capture', 'youtube_url', 'catalog_track', 'set_file')),
    source_url TEXT,
    upload_id UUID REFERENCES public.user_uploads(id) ON DELETE SET NULL,
    track_id UUID REFERENCES public.tracks(id) ON DELETE SET NULL,
    result_count INTEGER NOT NULL DEFAULT 0 CHECK (result_count >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS user_search_history_user_id_idx
    ON public.user_search_history (user_id, created_at DESC);

-- Biblioteca/crate compartida por usuario. Se añade user_id nullable de forma
-- deliberada: las filas antiguas no tienen propietario conocido todavía.
ALTER TABLE public.user_library
    ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES auth.users(id) ON DELETE CASCADE;

CREATE INDEX IF NOT EXISTS user_library_user_id_idx
    ON public.user_library (user_id, created_at DESC);

-- Se conserva deliberadamente la restricción UNIQUE(track_id, list_type)
-- existente. main.py todavía ejecuta ON CONFLICT (track_id, list_type),
-- y eliminarla en esta fase rompería /api/library.
-- La migración siguiente, después de adaptar FastAPI y asignar las filas
-- antiguas, podrá sustituirla por UNIQUE(user_id, track_id, list_type).

-- Playlists creadas por usuarios. La visibilidad se controla en la API y,
-- posteriormente, con políticas RLS si el backend deja de usar una conexión
-- administrativa de Supabase.
CREATE TABLE IF NOT EXISTS public.shared_playlists (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    visibility VARCHAR(20) NOT NULL DEFAULT 'private'
        CHECK (visibility IN ('private', 'unlisted', 'public')),
    share_token UUID NOT NULL DEFAULT gen_random_uuid() UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.shared_playlist_tracks (
    playlist_id UUID NOT NULL REFERENCES public.shared_playlists(id) ON DELETE CASCADE,
    track_id UUID NOT NULL REFERENCES public.tracks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (playlist_id, track_id),
    UNIQUE (playlist_id, position)
);

-- Crear automáticamente el perfil público después de cada alta en Supabase Auth.
-- SECURITY DEFINER permite que el trigger inserte aunque el cliente no tenga
-- permisos directos de escritura sobre public.profiles.
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER SET search_path = public
AS $$
BEGIN
    INSERT INTO public.profiles (id, display_name)
    VALUES (
        NEW.id,
        COALESCE(
            NEW.raw_user_meta_data->>'full_name',
            NEW.raw_user_meta_data->>'name',
            split_part(COALESCE(NEW.email, ''), '@', 1)
        )
    )
    ON CONFLICT (id) DO NOTHING;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
CREATE TRIGGER on_auth_user_created
    AFTER INSERT ON auth.users
    FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

-- Protección para accesos directos vía PostgREST/Supabase JS.
-- El backend FastAPI seguirá usando su conexión administrativa y debe filtrar
-- siempre por el user_id extraído del JWT verificado.
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.user_uploads ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.user_search_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.shared_playlists ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.shared_playlist_tracks ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS profiles_self_access ON public.profiles;
CREATE POLICY profiles_self_access ON public.profiles
    FOR ALL USING (auth.uid() = id) WITH CHECK (auth.uid() = id);

DROP POLICY IF EXISTS uploads_owner_access ON public.user_uploads;
CREATE POLICY uploads_owner_access ON public.user_uploads
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS history_owner_access ON public.user_search_history;
CREATE POLICY history_owner_access ON public.user_search_history
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

-- Solo las playlists marcadas como public son visibles sin ser propietario.
-- Las unlisted requieren que la API valide share_token antes de devolverlas.
DROP POLICY IF EXISTS playlists_owner_or_public ON public.shared_playlists;
CREATE POLICY playlists_owner_or_public ON public.shared_playlists
    FOR SELECT USING (auth.uid() = user_id OR visibility = 'public');

DROP POLICY IF EXISTS playlists_owner_write ON public.shared_playlists;
CREATE POLICY playlists_owner_write ON public.shared_playlists
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS playlist_tracks_owner_or_public ON public.shared_playlist_tracks;
CREATE POLICY playlist_tracks_owner_or_public ON public.shared_playlist_tracks
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM public.shared_playlists p
            WHERE p.id = playlist_id
              AND (p.user_id = auth.uid() OR p.visibility = 'public')
        )
    );

DROP POLICY IF EXISTS playlist_tracks_owner_write ON public.shared_playlist_tracks;
CREATE POLICY playlist_tracks_owner_write ON public.shared_playlist_tracks
    FOR ALL USING (
        EXISTS (
            SELECT 1 FROM public.shared_playlists p
            WHERE p.id = playlist_id AND p.user_id = auth.uid()
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM public.shared_playlists p
            WHERE p.id = playlist_id AND p.user_id = auth.uid()
        )
    );

-- user_library queda sin RLS en esta fase porque el endpoint actual aún es
-- global y no autentica usuarios. Se protegerá junto con la migración JWT.

-- Verificaciones de seguridad para que la migración falle antes de confirmar
-- si el esquema base esperado no existe.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'tracks'
    ) THEN
        RAISE EXCEPTION 'Falta public.tracks: no se puede preservar el catálogo existente';
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'tracks'
          AND column_name = 'embedding'
    ) THEN
        RAISE EXCEPTION 'Falta tracks.embedding: se cancela para proteger los vectores';
    END IF;
END $$;

COMMIT;

-- Siguiente migración, después de adaptar FastAPI y asignar las filas antiguas:
-- ALTER TABLE public.user_library
--     DROP CONSTRAINT IF EXISTS user_library_track_id_list_type_key;
-- CREATE UNIQUE INDEX user_library_user_track_list_uidx
--     ON public.user_library (user_id, track_id, list_type)
--     WHERE user_id IS NOT NULL;
-- ALTER TABLE public.user_library ALTER COLUMN user_id SET NOT NULL;
-- No ejecutar esa línea en esta fase.
