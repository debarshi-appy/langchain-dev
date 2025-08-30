import sqlite3
from langchain.tools import Tool
from pydantic import BaseModel
from typing import List

conn = sqlite3.connect("db.sqlite")

def list_tables():
    c = conn.cursor()
    try:
        c.execute("SELECT name FROM sqlite_master WHERE type='table';")
        rows =  c.fetchall()
        return "\n".join(row[0] for row in rows if row[0] is not None)
    except sqlite3.OperationalError as err:
        return f"The follwing error occured : {str(err)}"
    

def run_sqlite_query(query):
    c = conn.cursor()
    try:
        c.execute(query)
        return c.fetchall()
    except sqlite3.OperationalError as err:
        return f"The follwing error occured : {str(err)}"



class RunQueryArgsSchema(BaseModel):
    query: str
    
run_query_tool = Tool.from_function(
    name="run_sqlite_query",
    description="Run sql query",
    func=run_sqlite_query,
    args_schema=RunQueryArgsSchema #Important for more optimizing argument
)


def describe_tables(table_names):
    c = conn.cursor()
    tables = ", ".join("'" + table + "'" for table in table_names)
    try:
        rows = c.execute(f"SELECT sql FROM sqlite_master WHERE type='table' AND name IN ({tables});")
        return "\n".join(row[0] for row in rows if row[0] is not None)
    except sqlite3.OperationalError as err:
        return f"The follwing error occured : {str(err)}"
    

class DescribeTableArgSchema(BaseModel):
    table_names: List[str]

describe_table_tool = Tool.from_function(
    name="describe_tables",
    description="For given a list of table names, return schema of those tables",
    func=describe_tables,
    args_schema=DescribeTableArgSchema #Important for more optimizing argument
)

### Tool class can only accept one argument due to Legacy feature