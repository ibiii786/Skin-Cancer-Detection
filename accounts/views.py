from django.contrib.auth.forms import UserCreationForm
from django.urls import reverse_lazy
from django.views.generic.edit import CreateView
from .models import ContactMessage
from .forms import ContactMessageForm
from django.contrib import messages

def demo_login(request):
    """
    Automatic sign-in used by the one-click launcher (launcher/start.py).
    Only works when the launcher started the server (it sets a random token for that run),
    only for requests from this same computer, and only with the matching token.
    """
    import secrets
    from django.conf import settings
    from django.contrib.auth import get_user_model, login
    from django.http import Http404
    from django.shortcuts import redirect

    token = getattr(settings, 'DEMO_LOGIN_TOKEN', '')
    supplied = request.GET.get('token', '')
    is_local = request.META.get('REMOTE_ADDR') in ('127.0.0.1', '::1')
    if not token or not is_local or not secrets.compare_digest(supplied, token):
        raise Http404()

    User = get_user_model()
    user, created = User.objects.get_or_create(username='demo', defaults={'email': 'demo@localhost'})
    if created:
        user.set_unusable_password()
        user.save()
    login(request, user, backend='django.contrib.auth.backends.ModelBackend')
    return redirect('index')


class RegisterView(CreateView):
    form_class = UserCreationForm
    template_name = 'registration/register.html'
    success_url = reverse_lazy('login') 

class ContactMessageCreateView(CreateView):
    model = ContactMessage
    form_class = ContactMessageForm
    template_name = 'contact_us.html'
    success_url = reverse_lazy('accounts:contact-us') 

    def form_valid(self, form):
        response = super().form_valid(form)
        messages.success(self.request, "Your message has been sent successfully!")
        return response

    def form_invalid(self, form):
        messages.error(self.request, "There was an error with your submission. Please try again.")
        return super().form_invalid(form)