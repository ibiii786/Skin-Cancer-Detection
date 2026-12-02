from django.urls import path
from .views import RegisterView, ContactMessageCreateView, demo_login
app_name = 'accounts'
urlpatterns = [
    path('demo-login/', demo_login, name='demo-login'),
    path('register/', RegisterView.as_view(), name='register'),
    path('contact-us/', ContactMessageCreateView.as_view(), name='contact-us'),
]
