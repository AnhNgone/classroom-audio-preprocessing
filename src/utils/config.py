"""Configuration management"""
import yaml
from pathlib import Path
from typing import Any, Dict
import os

class Config:
    """Load and manage YAML configuration files"""
    
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> Dict:
        """Load YAML config file with environment variable substitution"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            content = f.read()
            
        # Replace environment variables ${VAR_NAME}
        import re
        pattern = r'\$\{([^}]+)\}'
        
        def replace_env(match):
            var_name = match.group(1)
            # Support format: ${oc.env:VAR_NAME}
            if var_name.startswith('oc.env:'):
                var_name = var_name.replace('oc.env:', '')
            return os.getenv(var_name, '')
        
        content = re.sub(pattern, replace_env, content)
        return yaml.safe_load(content)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get config value with nested key support
        Example: config.get('audio.target_sample_rate', 16000)
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            
            if value is None:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """Set config value"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, output_path: str = None):
        """Save config to file"""
        save_path = Path(output_path) if output_path else self.config_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)