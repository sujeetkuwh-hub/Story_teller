import os

import streamlit as st

from rag_uti import process_documents_to_chroma_db, answer_question

#set the working directory
working_dir=os.path.dirname(os.path.abspath(__file__))

st.title("📑Seeking Sujeet's Advice-But first, share your story")


#file uploader widget

uploaded_file=st.file_uploader("upload a PDF file",type=["pdf"])
if uploaded_file is not None:
    #define a save path
    save_path=os.path.join(working_dir,uploaded_file.name)
    #save the file
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())


    process_document=process_documents_to_chroma_db(uploaded_file.name)
    st.info("Document Processed Successfully")

#text widget to get user input
user_question=st.text_input("Enter your question here about document")

if st.button("answer"):
    answer=answer_question(user_question)

    st.markdown("### Llama-3.3-708 Response")
    st.markdown(answer)


