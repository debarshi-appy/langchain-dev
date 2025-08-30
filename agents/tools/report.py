from langchain.tools import StructuredTool
from pydantic.v1 import BaseModel


def write_report(file_name, html):
    with open(file_name, 'w') as f:
        f.write(html)


class WriteReportArgSchema(BaseModel):
    file_name: str
    html: str


write_report_tool = StructuredTool.from_function(
    name="write_report",
    description="Write a HTML file into disk. Use this tool whenever someone ask for a report",
    func=write_report,
    args_schema=WriteReportArgSchema #Important for more optimizing argument
)