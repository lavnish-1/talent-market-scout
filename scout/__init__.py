"""Load .env before any other scout module reads configuration.

config.py reads environment variables when it is first imported, so the .env
file must be loaded first. Importing the package always runs this file first.
"""

from dotenv import load_dotenv

load_dotenv()
