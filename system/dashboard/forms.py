from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import Group, User

from .models import ViolationIncident


POOL_ADMIN_GROUP = 'Pool Administrators'
ROLE_CHOICES = (
    ('staff', 'Pool staff'),
    ('admin', 'Pool administrator'),
)


class AccountCreationForm(UserCreationForm):
    email = forms.EmailField(required=False)
    role = forms.ChoiceField(choices=ROLE_CHOICES)

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ('username', 'email')

    def save(self, commit=True):
        user = super().save(commit=commit)
        if commit and self.cleaned_data['role'] == 'admin':
            group, _ = Group.objects.get_or_create(name=POOL_ADMIN_GROUP)
            user.groups.add(group)
        return user


class ViolationCustomerForm(forms.ModelForm):
    class Meta:
        model = ViolationIncident
        fields = (
            'cottage_number',
            'customer_name',
            'customer_phone',
            'customer_address',
        )
