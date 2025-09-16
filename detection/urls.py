from django.urls import path
from . import views

urlpatterns = [
    path('', views.detect_image, name='home'),  
    path('detect/', views.detect_image, name='detect_image'),  # 👈 New URL for detection
]
