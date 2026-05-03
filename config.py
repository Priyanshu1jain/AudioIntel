import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'you-will-never-guess-deepsense'
    UPLOAD_FOLDER = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'uploads')
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB max upload size
    
    # Model paths/configs
    MODEL_DIR = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'models')
