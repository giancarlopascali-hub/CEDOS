import os

from flask import request


def is_hosted_environment():
    environment = os.environ.get('ENVIRONMENT', '').strip().lower()
    hostname = (request.host or '').split(':', 1)[0].strip().lower()
    return (
        environment in ('production', 'prod')
        or bool(os.environ.get('SPACE_ID'))
        or bool(os.environ.get('HF_SPACE'))
        or hostname.endswith('.hf.space')
    )
