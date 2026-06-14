"""
API Middleware
CORS, error handling, logging
"""

from flask import jsonify
from functools import wraps
import logging
import time

logger = logging.getLogger(__name__)


def handle_errors(f):
    """Error handling decorator"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {f.__name__}: {e}", exc_info=True)
            return jsonify({
                'status': 'error',
                'message': str(e)
            }), 500
    return decorated_function


def log_request(f):
    """Request logging decorator"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        start_time = time.time()
        
        result = f(*args, **kwargs)
        
        duration = time.time() - start_time
        logger.info(f"{f.__name__} completed in {duration:.3f}s")
        
        return result
    return decorated_function