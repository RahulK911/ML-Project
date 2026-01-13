from django.urls import path
from PneumoniaDetection import views
urlpatterns = [
    path('',views.CheckPneumonia,name="CheckPneumonia"),
]
