"""
Alternative entry point for Streamlit deployment on Hugging Face Spaces
"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the app
from app import *
