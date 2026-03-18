wsl
source ~/venv_climate/bin/activate
cd backend
uvicorn backend.main:app --reload --port 8000

cd frontend
npm run start
