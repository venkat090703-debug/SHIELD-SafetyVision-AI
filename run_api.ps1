# Start the FastAPI backend -> http://localhost:8000/docs
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
