-- SOUND DIGGER BEAT - Fase 1, Paso 2: biblioteca por usuario
-- Ejecutar SOLO después de:
--   1) probar login y JWT en frontend/backend;
--   2) decidir el propietario de cada fila histórica;
--   3) confirmar que user_library.user_id no contiene NULL.
-- Esta migración no asigna automáticamente filas antiguas para evitar
-- entregar la biblioteca histórica al usuario equivocado.

BEGIN;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'user_library'
          AND column_name = 'user_id'
    ) THEN
        RAISE EXCEPTION 'Falta user_library.user_id: ejecutar primero 001_phase1_multiuser.sql';
    END IF;

    IF EXISTS (SELECT 1 FROM public.user_library WHERE user_id IS NULL) THEN
        RAISE EXCEPTION 'Hay filas históricas sin propietario en user_library; asígnalas antes de ejecutar 002';
    END IF;
END $$;

-- El backend de la siguiente fase usará la identidad verificada y esta clave.
ALTER TABLE public.user_library
    DROP CONSTRAINT IF EXISTS user_library_track_id_list_type_key;

CREATE UNIQUE INDEX IF NOT EXISTS user_library_user_track_list_uidx
    ON public.user_library (user_id, track_id, list_type);

ALTER TABLE public.user_library
    ALTER COLUMN user_id SET NOT NULL;

-- Protección para accesos directos vía PostgREST/Supabase JS.
ALTER TABLE public.user_library ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS library_owner_access ON public.user_library;
CREATE POLICY library_owner_access ON public.user_library
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

COMMIT;
