"""
Cache Manager for Live Market Data
Implements time-based caching to avoid excessive scraping
"""

import json
import os
from datetime import datetime, timedelta
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


class CacheManager:
    """Manages caching of live market data"""
    
    def __init__(self, config):
        self.config = config
        self.cache_file = os.path.join(
            config.LIVE_DATA_DIR,
            'live_market_cache.json'
        )
        self.cache_duration = config.CACHE_DURATION
        
        # Ensure directory exists
        os.makedirs(config.LIVE_DATA_DIR, exist_ok=True)
    
    def get_cached_data(self) -> Optional[List[Dict]]:
        """
        Retrieve cached data if still valid
        
        Returns:
            Cached data or None if expired/invalid
        """
        try:
            if not os.path.exists(self.cache_file):
                return None
            
            with open(self.cache_file, 'r') as f:
                cache = json.load(f)
            
            # Check if cache is still valid
            cached_time = datetime.fromisoformat(cache['timestamp'])
            now = datetime.now()
            
            if (now - cached_time).total_seconds() < self.cache_duration:
                logger.info("Returning cached market data")
                return cache['data']
            else:
                logger.info("Cache expired")
                return None
                
        except Exception as e:
            logger.error(f"Error reading cache: {e}")
            return None
    
    def save_to_cache(self, data: List[Dict]) -> bool:
        """
        Save data to cache
        
        Args:
            data: Market data to cache
            
        Returns:
            True if successful, False otherwise
        """
        try:
            cache = {
                'timestamp': datetime.now().isoformat(),
                'data': data
            }
            
            with open(self.cache_file, 'w') as f:
                json.dump(cache, f, indent=2)
            
            logger.info("Market data cached successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error saving cache: {e}")
            return False
    
    def clear_cache(self) -> bool:
        """Clear the cache file"""
        try:
            if os.path.exists(self.cache_file):
                os.remove(self.cache_file)
                logger.info("Cache cleared")
            return True
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
            return False