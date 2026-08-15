#!/usr/bin/env python3
import os
from dotenv import load_dotenv

# Load the secret .env used by Hermes (outside the repo)
load_dotenv(dotenv_path=os.path.expanduser('~/.hermes/.env'))

github_token = os.getenv('GITHUB_TOKEN')
print(bool(github_token))
