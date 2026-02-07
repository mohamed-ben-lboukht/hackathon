"""
Infrastructure — DuckDB SQL Database for structured queries.
"""

import pandas as pd
import duckdb


class SQLDatabase:
    """DuckDB-based SQL interface for structured facility queries."""

    TABLE_NAME = "facilities"

    def __init__(self):
        self.conn = None

    def load_data(self, df: pd.DataFrame):
        """Load processed dataframe into DuckDB."""
        self.conn = duckdb.connect(":memory:")

        sql_cols = [
            "pk_unique_id", "name", "facilityTypeId", "operatorTypeId",
            "address_city", "address_stateOrRegion", "address_country",
            "yearEstablished", "acceptsVolunteers", "numberDoctors", "capacity",
            "email", "specialty_count", "has_contact", "completeness_score",
            "latitude", "longitude", "region", "city",
        ]
        df_sql = df[[c for c in sql_cols if c in df.columns]].copy()
        df_sql["specialties_list"] = df["specialties_parsed"].apply(lambda x: ", ".join(x) if x else "")
        df_sql["procedures_list"] = df["procedure_parsed"].apply(lambda x: ", ".join(x) if x else "")
        df_sql["equipment_list"] = df["equipment_parsed"].apply(lambda x: ", ".join(x) if x else "")
        df_sql["capabilities_list"] = df["capability_parsed"].apply(lambda x: ", ".join(x) if x else "")
        df_sql["procedure_count"] = df["procedure_parsed"].apply(len)
        df_sql["equipment_count"] = df["equipment_parsed"].apply(len)
        df_sql["capability_count"] = df["capability_parsed"].apply(len)
        if "description" in df.columns:
            df_sql["description"] = df["description"].fillna("")

        self.conn.execute(f"CREATE TABLE {self.TABLE_NAME} AS SELECT * FROM df_sql")
        count = self.conn.execute(f"SELECT COUNT(*) FROM {self.TABLE_NAME}").fetchone()[0]
        print(f"  [SQLDatabase] Loaded {count} rows into '{self.TABLE_NAME}'")

    def query(self, sql: str) -> pd.DataFrame:
        """Execute SQL and return DataFrame."""
        try:
            return self.conn.execute(sql).fetchdf()
        except Exception as e:
            return pd.DataFrame({"error": [str(e)]})

    def get_schema(self) -> str:
        """Return table schema as string."""
        result = self.conn.execute(f"DESCRIBE {self.TABLE_NAME}").fetchdf()
        lines = [f"Table: {self.TABLE_NAME}", "Columns:"]
        for _, row in result.iterrows():
            lines.append(f"  - {row['column_name']} ({row['column_type']})")
        return "\n".join(lines)
