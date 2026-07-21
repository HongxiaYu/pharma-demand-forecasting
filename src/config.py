import yaml

config_path = "config.yaml"

def load_config():
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def save_config(config):
    with open(config_path, 'w') as f:
        for i, (key, value) in enumerate(config.items()):
            if i > 0:
                f.write('\n')  # Add blank line between blocks
            yaml.dump({key: value}, f, sort_keys=False, default_flow_style=False)

def update_active_data_config(active_data_path: str, version_info: dict):
    config = load_config()
    config['data']['active'] = active_data_path
    versions = config.setdefault('data', {}).setdefault('versions', [])
    versions.insert(0, version_info)  # Insert at the beginning

    config["active_data"] = active_data_path
    save_config(config)

def get_active_data_path() -> str:
    config = load_config()
    return config['data']['active']

def get_active_model() -> str:
    config = load_config()
    return config['active_model']


def update_active_traning_config(best_model_path: str, training_info: dict):
    config = load_config()
    config['training']['active_model'] = best_model_path
    versions = config.setdefault('training', {}).setdefault('versions', [])
    versions.insert(0, training_info)

    config["active_model"] = best_model_path
    save_config(config)

