from django.contrib import admin
from .models import MacroAlert, AnalysisReport


@admin.register(MacroAlert)
class MacroAlertAdmin(admin.ModelAdmin):
    list_display = ['session', 'level', 'message', 'is_acknowledged', 'created_at']
    list_filter = ['level', 'is_acknowledged']
    readonly_fields = ['session', 'level', 'message', 'created_at']


@admin.register(AnalysisReport)
class AnalysisReportAdmin(admin.ModelAdmin):
    list_display = ['session', 'final_decision', 'requested_by', 'requested_at']
    list_filter = ['final_decision']
    readonly_fields = ['session', 'requested_by', 'requested_at']
