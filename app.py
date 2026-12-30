"""
app.py
Canonical entrypoint alias delegating to streamlit_app.main() so Streamlit
Community Cloud works cleanly whether configured with `app.py` or `streamlit_app.py`.
"""

from streamlit_app import main

main()
