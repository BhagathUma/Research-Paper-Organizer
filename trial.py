import pymupdf.layout
import pymupdf4llm

doc= pymupdf.open('paper.pdf')
page=doc[0]
search_item="Abstract"

text=page.get_text('blocks')
for block in text:
    if(search_item in block[4]):
        print(block[4],'\n\n')

