import ok
from src.config import config, key_config_option
from src.cleanup import cleanup_workspace

if __name__ == '__main__':
    config['debug'] = True
    try:
        cleanup_workspace(key_schema=tuple(key_config_option.default_config))
    except Exception as e:
        print('cleanup skipped:', e)
    ok = ok.OK(config)
    ok.start()
