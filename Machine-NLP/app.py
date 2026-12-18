
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page configuration
st.set_page_config(
    page_title="Machine Translation System",
    page_icon="🌍"
)

# Application title
st.title("Machine Translation System")
st.subheader("English to Hindi Translation Using NLP")

# Load translation model
@st.cache_resource
def load_model():
    
        tokenizer=AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
        model=AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
        return tokenizer, model
    

# Load model
with st.spinner("Loading NLP Model..."):
    translator = load_model()

# Get user input
input_text = st.text_area(
    "Enter English Sentence:"
)

# Translate button
if st.button("Translate"):
    if input_text.strip():
        tokenizer, model=translator
        inputs=tokenizer(input_text.strip(), return_tensors="pt")
        output=model.generate(**inputs)
        result=[{"generated_text":tokenizer.decode(output[0], skip_special_tokens=True)}]

        st.success("Translation Successful!")

        st.write("Hindi Translation:")
        st.write(result[0]["generated_text"])

    else:
        st.warning("Please enter some text.")
