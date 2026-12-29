"""Start the telemetry viewer:  uv run python -m viewer   then open http://127.0.0.1:8050"""
import webbrowser

from viewer.app import app

if __name__ == "__main__":
    url = "http://127.0.0.1:8050"
    print(f"Telemetry viewer running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    app.run(debug=False, port=8050)
