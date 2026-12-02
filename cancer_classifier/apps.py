import os
import threading

from django.apps import AppConfig


class CancerClassifierConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'cancer_classifier'

    def ready(self):
        # The one-click launcher sets SKIN_WARMUP=1 so the AI model loads in the background
        # while the website starts; otherwise the first upload would wait ~30-60 s for it.
        if os.environ.get('SKIN_WARMUP') == '1':
            def _warm():
                try:
                    from . import views
                    if views.get_model() is not None:
                        print('AI model loaded and ready.', flush=True)
                except Exception as e:
                    print(f'Warning: model warm-up failed: {e}', flush=True)
            threading.Thread(target=_warm, daemon=True).start()
