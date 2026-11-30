import pytest

from database.db_manager import UnsafeSQLError, _apply_limit, _validate_sql, get_readonly_engine, run_sql


@pytest.mark.parametrize("sql", [
    "SELECT food FROM protein_sources__foods WHERE category = 'plant'",
    "WITH t AS (SELECT category, AVG(amino_acid_score) s FROM protein_sources__foods GROUP BY category) SELECT * FROM t",
    "SELECT food FROM protein_sources__foods UNION SELECT category FROM protein_sources__foods",
    'SELECT food AS "update" FROM protein_sources__foods WHERE food <> \'10:30\'',
])
def test_read_queries_run(protein_db, sql):
    assert run_sql(sql) is not None


@pytest.mark.parametrize("sql", [
    "DROP TABLE protein_sources__foods",
    "SELECT 1; DELETE FROM protein_sources__foods",
    "INSERT INTO protein_sources__foods(food) VALUES ('x')",
    "UPDATE protein_sources__foods SET food = 'x'",
    "CREATE TABLE z AS SELECT 1",
    "ATTACH DATABASE 'x.db' AS x",
    "PRAGMA table_info(protein_sources__foods)",
    "SELECT load_extension('evil')",
])
def test_writes_and_escapes_rejected(protein_db, sql):
    with pytest.raises(UnsafeSQLError):
        run_sql(sql)


def test_limit_is_added_and_capped():
    assert _apply_limit(_validate_sql("SELECT food FROM t")).endswith("LIMIT 500")
    assert _apply_limit(_validate_sql("SELECT food FROM t LIMIT 100000")).endswith("LIMIT 500")
    assert _apply_limit(_validate_sql("SELECT food FROM t LIMIT 10")).endswith("LIMIT 10")


def test_readonly_engine_blocks_writes_at_database_level(protein_db):
    with pytest.raises(Exception, match="readonly"):
        with get_readonly_engine().connect() as conn:
            conn.exec_driver_sql("DELETE FROM protein_sources__foods")


def test_schema_lists_categorical_values(protein_db):
    from database.db_manager import get_schema_description
    from ingestion.versioning import bump_data_version

    bump_data_version()
    schema = get_schema_description()
    assert "protein_sources__foods" in schema and "'plant'" in schema
