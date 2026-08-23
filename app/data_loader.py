import os
import glob
import frontmatter
from pathlib import Path
import datetime
from langchain_text_splitters import MarkdownHeaderTextSplitter

base_dir=Path(__file__).resolve().parent.parent

def load_and_chunk_documents(kb_dir_path:str):
    """
    Reads markdown files, extracts frontmatter, and chunks by headings.
    """
    documents=[]

    # Define which headings we want to split on and track in metadata
    headers_to_split_on=[
        ("#","Heading 1"),
        ("##","Heading 2"),
        ("###","Heading 3")
    ]
    markdown_splitter=MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

    md_files=glob.glob(os.path.join(kb_dir_path,"**","*.md"),recursive=True)

    # Iterate through all markdown files in the knowledge-base directory
    for file_path in md_files:
        filename=os.path.basename(file_path) 

        with open(file_path,"r",encoding="utf-8") as f:
            # Parse YAML frontmatter and the actual markdown content
            post=frontmatter.load(f)
            content=post.content
            metadata=post.metadata

            # Split the document into chunks based on headings
            chunks=markdown_splitter.split_text(content)
            for chunk in chunks:
                chunk.metadata["source"]=filename

                # Copy over any other useful frontmatter attributes
                for key,val in metadata.items():
                    if isinstance(val,(datetime.date,datetime.datetime)):
                        chunk.metadata[key]=val.isoformat()
                    else: chunk.metadata[key]=val

                documents.append(chunk)

    return documents

if __name__=="__main__":
    docs=load_and_chunk_documents(f"{base_dir}/knowledge-base")
    print(f"loaded {len(docs)} chunks")
    if docs:
        print("Sample metadata: ",docs[0].metadata)