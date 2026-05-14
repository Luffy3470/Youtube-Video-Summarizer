import os
import streamlit as st

from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Load Groq model
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Prompt template
prompt = ChatPromptTemplate.from_template(
    """
    Summarize the following YouTube video transcript clearly.

    Transcript:
    {transcript}
    """
)

# Output parser
parser = StrOutputParser()

# Create chain
chain = prompt | llm | parser

# Streamlit UI
st.title("YouTube Video Summarizer")

youtube_url = st.text_input("Enter YouTube URL")

if youtube_url:

    try:

        # Extract video ID
        video_id = youtube_url.split("v=")[1].split("&")[0]

        # Create API object
        api = YouTubeTranscriptApi()

        # Fetch available transcript manually
        fetched_transcript = api.list(video_id)

        transcript = None

        # Try manually created transcript first
        try:
            transcript = fetched_transcript.find_manually_created_transcript(
                fetched_transcript._manually_created_transcripts.keys()
            )
        except:
            # Otherwise use generated transcript
            transcript = fetched_transcript.find_generated_transcript(
                fetched_transcript._generated_transcripts.keys()
            )

        # Fetch transcript data
        transcript_data = transcript.fetch()

        # Convert transcript to text
        transcript_text = ""

        for item in transcript_data:
            transcript_text += item.text + " "

        st.subheader("Generating Summary...")

        # Generate summary
        response = chain.invoke({
            "transcript": transcript_text[:4000]
        })

        st.subheader("Summary")

        st.write(response)

    except Exception as e:

        st.error(f"Error: {e}")