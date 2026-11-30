{{- define "graphiti-mcp.name" -}}graphiti-mcp{{- end -}}
{{- define "graphiti-mcp.labels" -}}
app.kubernetes.io/name: {{ include "graphiti-mcp.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
{{- define "graphiti-mcp.secretName" -}}
{{- if .Values.externalSecret.enabled }}{{ include "graphiti-mcp.name" . }}-es{{ else }}{{ include "graphiti-mcp.name" . }}{{ end -}}
{{- end -}}
