# -*- coding: utf-8 -*-
"""
Flask App - Invoice Forecast Deep Learning Demo
Simplified & Modular Architecture with Enhanced Features

Architecture:
- Model 1 (CNN): Hoa don giay -> Hoa don dien tu  
- Model 2 (LSTM): Historical Data -> Quantity Forecast
- Logging: Comprehensive logging system
- Database: SQLite for persistent storage
- Validation: Input validation and error handling
- Export: CSV/JSON/Excel export capabilities
"""

import os
import warnings
import logging

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')
warnings.filterwarnings('ignore', category=UserWarning, module='keras')
warnings.filterwarnings('ignore', category=UserWarning, module='google.protobuf')
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('keras').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

from flask import Flask, render_template, jsonify

# Import configuration
from config import TEMPLATE_DIR, STATIC_DIR, FLASK_HOST, FLASK_PORT, FLASK_DEBUG

# Import services
from services import initialize_models

# Import API blueprints
from api import model1_bp, model2_bp, history_bp

# Import utilities
from utils.logger import setup_logging, get_logger
from utils.error_handlers import register_error_handlers
from utils.database import init_database


def create_app():
    """Factory function to create Flask app with all features"""
    
    # Setup logging first
    setup_logging()
    logger = get_logger(__name__)
    logger.info("=" * 60)
    logger.info("STARTING FLASK APPLICATION")
    logger.info("=" * 60)
    
    # Create Flask app
    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR)
    )
    
    # Configure app
    app.config['JSON_AS_ASCII'] = False
    app.config['ENCODING'] = 'utf-8'
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
    logger.info("Flask app configured")
    
    # Initialize database
    try:
        init_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    # Initialize models
    try:
        initialize_models()
        logger.info("Models initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize models: {e}")
    
    # Register error handlers
    register_error_handlers(app)
    logger.info("Error handlers registered")
    
    # Register blueprints
    app.register_blueprint(model1_bp)
    app.register_blueprint(model2_bp)
    app.register_blueprint(history_bp)
    logger.info("API blueprints registered:")
    logger.info(f"  - {model1_bp.name}: {model1_bp.url_prefix}")
    logger.info(f"  - {model2_bp.name}: {model2_bp.url_prefix}")
    logger.info(f"  - {history_bp.name}: {history_bp.url_prefix}")
    
    # Homepage route
    @app.route('/')
    def index():
        """Main page"""
        try:
            return render_template('index.html')
        except Exception as e:
            logger.error(f"Error loading index page: {e}")
            return f"<html><body><h1>Error loading page</h1><p>{str(e)}</p></body></html>"
    
    # Health check
    @app.route('/health')
    def health():
        """Health check endpoint"""
        return jsonify({
            'status': 'healthy',
            'service': 'Retail Prediction System'
        })
    
    logger.info("Application ready!")
    
    return app


def main():
    """Run the application"""
    
    # Create app
    app = create_app()
    logger = get_logger(__name__)
    
    # Get configuration
    port = int(os.environ.get('PORT', FLASK_PORT))
    debug = os.environ.get('DEBUG', str(FLASK_DEBUG)).lower() == 'true'
    
    logger.info("=" * 60)
    logger.info(f"STARTING SERVER")
    logger.info(f"  Host: {FLASK_HOST}")
    logger.info(f"  Port: {port}")
    logger.info(f"  Debug: {debug}")
    logger.info(f"  URL: http://{FLASK_HOST}:{port}")
    logger.info("=" * 60)
    
    # Run server
    app.run(
        host=FLASK_HOST,
        port=port,
        debug=debug
    )


if __name__ == '__main__':
    main()

