import sys

from src import supabase_db as _supabase_db

sys.modules[__name__] = _supabase_db
