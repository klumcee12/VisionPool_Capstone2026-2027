import re

from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import Group, User

from .models import WEEKDAYS, Camera, ResortPhoto, SiteSettings, ViolationIncident


POOL_ADMIN_GROUP = 'Pool Administrators'
ROLE_CHOICES = (
    ('staff', 'Pool staff'),
    ('admin', 'Pool administrator'),
)
MAX_IMAGE_MB = 8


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
        labels = {
            'cottage_number': 'Cottage no.',
            'customer_name': 'Payer / violator name',
            'customer_address': 'Address',
            'customer_phone': 'Telephone (optional)',
        }


def _check_image_size(image):
    if image and hasattr(image, 'size') and image.size > MAX_IMAGE_MB * 1024 * 1024:
        raise forms.ValidationError(f'Images must be {MAX_IMAGE_MB} MB or smaller.')
    return image


class ResortProfileForm(forms.ModelForm):
    remove_logo = forms.BooleanField(required=False, label='Remove the current logo')

    class Meta:
        model = SiteSettings
        fields = ('resort_name', 'tagline', 'address', 'contact_phone', 'contact_email', 'about',
                  'logo', 'availability_status', 'availability_note')
        widgets = {'about': forms.Textarea(attrs={'rows': 4})}
        labels = {'availability_status': 'Availability', 'availability_note': 'Availability note'}
        help_texts = {'availability_note': 'Shown under the availability badge, e.g. "Cottages 1-8 open this weekend".'}

    def clean_logo(self):
        return _check_image_size(self.cleaned_data.get('logo'))

    def save(self, commit=True):
        site = super().save(commit=False)
        if self.cleaned_data.get('remove_logo') and not self.files.get('logo'):
            site.logo.delete(save=False)
            site.logo = ''
        if commit:
            site.save()
        return site


class OperatingHoursForm(forms.ModelForm):
    days = forms.TypedMultipleChoiceField(
        choices=WEEKDAYS, coerce=int, widget=forms.CheckboxSelectMultiple,
        required=False, label='Open days')

    class Meta:
        model = SiteSettings
        fields = ('opening_time', 'closing_time')
        widgets = {
            'opening_time': forms.TimeInput(attrs={'type': 'time'}, format='%H:%M'),
            'closing_time': forms.TimeInput(attrs={'type': 'time'}, format='%H:%M'),
        }
        help_texts = {'closing_time': 'A closing time earlier than the opening time means the pool '
                                      'stays open past midnight. Same time for both = open all day.'}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['days'].initial = sorted(self.instance.open_day_numbers)

    def save(self, commit=True):
        site = super().save(commit=False)
        site.open_days = ''.join(str(d) for d in sorted(set(self.cleaned_data['days'])))
        if commit:
            site.save()
        return site


class StaffUniformForm(forms.ModelForm):
    class Meta:
        model = SiteSettings
        fields = ('ignore_staff', 'staff_uniform_color')
        widgets = {'staff_uniform_color': forms.TextInput(attrs={'type': 'color'})}
        labels = {'ignore_staff': 'Do not flag staff in uniform',
                  'staff_uniform_color': 'Uniform shirt colour'}

    def clean_staff_uniform_color(self):
        value = self.cleaned_data['staff_uniform_color'].strip()
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', value):
            raise forms.ValidationError('Pick a colour such as #1d4ed8.')
        return value.lower()


class ResortPhotoForm(forms.ModelForm):
    class Meta:
        model = ResortPhoto
        fields = ('image', 'caption')

    def clean_image(self):
        return _check_image_size(self.cleaned_data.get('image'))


class CameraForm(forms.ModelForm):
    class Meta:
        model = Camera
        fields = ('name', 'pool_area', 'source', 'enabled')
        labels = {'source': 'Video source'}
        help_texts = {'source': 'Webcam number (0, 1 ...), an RTSP/HTTP stream URL, or a video file '
                                'path relative to the project folder.'}
        widgets = {'source': forms.TextInput(attrs={'list': 'videoFiles',
                                                    'placeholder': 'rtsp://user:pass@192.168.1.20/stream1'})}

    def clean_source(self):
        value = self.cleaned_data['source'].strip()
        if not value:
            raise forms.ValidationError('Enter a video source.')
        probe = Camera(source=value)
        if probe.is_file and not isinstance(probe.parsed_source, int):
            from pathlib import Path
            if not Path(probe.parsed_source).is_file():
                raise forms.ValidationError(f'No video file found at {probe.parsed_source}.')
        return value
