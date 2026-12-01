"""正式基准月报入口及工作簿写入。"""
from datetime import datetime
import sys

from baseline_storage import PROJECT


def report():
    from leader_swing_adaptive_report import report as active_report
    return active_report()


def write_sheets(target,sheets,as_of):
    sys.path.insert(0,str(PROJECT/'.tools/tmp/annual-report-writer'))
    import xlsxwriter
    pending = target.with_suffix('.pending.xlsx')
    with xlsxwriter.Workbook(pending) as wb:
        wb.set_properties({'created':datetime.fromisoformat(as_of)})
        fmt = wb.add_format({'num_format':'#,##0.00;[Red](#,##0.00);0.00'})
        average_fmt = wb.add_format({'num_format':'0.0000'})
        for title,heading,rows in sheets:
            sheet = wb.add_worksheet(title)
            columns = heading.split()
            sheet.freeze_panes(1,3)
            for j,h in enumerate(columns):
                sheet.set_column(j,j,100 if h=='说明' else max(16,len(h)*2+2))
            for i,row in enumerate(rows,1):
                for j,v in enumerate(row):
                    number_fmt = average_fmt if columns[j] in ('前一日均线','信号均线','信号净浮盈率%','净浮盈率%') else fmt
                    sheet.write(i,j,v,number_fmt if isinstance(v,float) else None)
            if rows:
                sheet.add_table(0,0,len(rows),len(columns)-1,{'columns':[{'header':h} for h in columns]})
            else:
                sheet.write_row(0,0,columns)
    pending.replace(target)
