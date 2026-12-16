#!/usr/bin/env bash
# One-shot provisioning + first deployment of the RAG API on Azure.
# Run in Azure Cloud Shell (bash) or any shell with Azure CLI, after `az login`.
#
#   export API_KEY=$(openssl rand -hex 32)      # the key clients send as x-api-key
#   bash infra/deploy.sh
#
# Everything lands in one resource group, so `az group delete -n $RG` removes it all.
set -euo pipefail

# ---------- settings (override with environment variables) ----------
PREFIX=${PREFIX:-rag$RANDOM}              # globally unique, lowercase letters/digits; export it to re-run
RG=${RG:-rg-rag-azure}
LOCATION=${LOCATION:-swedencentral}       # region with Azure OpenAI capacity for the models below
CHAT_MODEL=${CHAT_MODEL:-gpt-4.1-mini}
CHAT_VERSION=${CHAT_VERSION:-2025-04-14}
EMBED_MODEL=${EMBED_MODEL:-text-embedding-3-small}
EMBED_VERSION=${EMBED_VERSION:-1}
# Check what your region offers:  az cognitiveservices model list -l $LOCATION -o table
: "${API_KEY:?set API_KEY first, e.g. export API_KEY=\$(openssl rand -hex 32)}"

OPENAI=${PREFIX}-aoai
SEARCH=${PREFIX}-search
ACR=${PREFIX//-/}acr
LAW=${PREFIX}-logs
APPI=${PREFIX}-appi
ENV=${PREFIX}-env
APP=${PREFIX}-api
INDEX=company-kb

echo "PREFIX=$PREFIX (export PREFIX=$PREFIX to re-run with the same names)"
az config set extension.use_dynamic_install=yes_without_prompt >/dev/null
ME=$(az ad signed-in-user show --query id -o tsv)

echo "== resource group"
az group create -n "$RG" -l "$LOCATION" -o none

echo "== Azure OpenAI + model deployments"
az cognitiveservices account create -n "$OPENAI" -g "$RG" -l "$LOCATION" \
  --kind OpenAI --sku S0 --custom-domain "$OPENAI" --yes -o none
az cognitiveservices account deployment create -n "$OPENAI" -g "$RG" \
  --deployment-name "$CHAT_MODEL" --model-name "$CHAT_MODEL" --model-version "$CHAT_VERSION" \
  --model-format OpenAI --sku-name GlobalStandard --sku-capacity 20 -o none
az cognitiveservices account deployment create -n "$OPENAI" -g "$RG" \
  --deployment-name "$EMBED_MODEL" --model-name "$EMBED_MODEL" --model-version "$EMBED_VERSION" \
  --model-format OpenAI --sku-name GlobalStandard --sku-capacity 20 -o none
OPENAI_ID=$(az cognitiveservices account show -n "$OPENAI" -g "$RG" --query id -o tsv)
OPENAI_ENDPOINT="https://${OPENAI}.openai.azure.com"

echo "== Azure AI Search (free tier, Entra ID or key auth)"
az search service create -n "$SEARCH" -g "$RG" -l "$LOCATION" --sku free \
  --auth-options aadOrApiKey --aad-auth-failure-mode http401WithBearerChallenge -o none
SEARCH_ID=$(az search service show -n "$SEARCH" -g "$RG" --query id -o tsv)
SEARCH_ENDPOINT="https://${SEARCH}.search.windows.net"

echo "== container registry, logs, Application Insights"
az acr create -n "$ACR" -g "$RG" -l "$LOCATION" --sku Standard -o none   # Standard is in the 12-month free offer
az monitor log-analytics workspace create -n "$LAW" -g "$RG" -l "$LOCATION" -o none
LAW_ID=$(az monitor log-analytics workspace show -n "$LAW" -g "$RG" --query customerId -o tsv)
LAW_KEY=$(az monitor log-analytics workspace get-shared-keys -n "$LAW" -g "$RG" --query primarySharedKey -o tsv)
LAW_RES=$(az monitor log-analytics workspace show -n "$LAW" -g "$RG" --query id -o tsv)
az monitor app-insights component create -a "$APPI" -g "$RG" -l "$LOCATION" --workspace "$LAW_RES" -o none
APPI_CS=$(az monitor app-insights component show -a "$APPI" -g "$RG" --query connectionString -o tsv)

echo "== your own access (to run ingestion from your laptop with az login)"
az role assignment create --assignee-object-id "$ME" --assignee-principal-type User --role "Cognitive Services OpenAI User" --scope "$OPENAI_ID" -o none
az role assignment create --assignee-object-id "$ME" --assignee-principal-type User --role "Search Service Contributor" --scope "$SEARCH_ID" -o none
az role assignment create --assignee-object-id "$ME" --assignee-principal-type User --role "Search Index Data Contributor" --scope "$SEARCH_ID" -o none

echo "== build the image in ACR (no local Docker needed)"
az acr build -r "$ACR" -t rag-api:v1 ./backend -o none

echo "== Container Apps environment + app (scale to zero)"
az containerapp env create -n "$ENV" -g "$RG" -l "$LOCATION" \
  --logs-workspace-id "$LAW_ID" --logs-workspace-key "$LAW_KEY" -o none
# Start from a public image, give the app its identity and AcrPull, then switch to our image.
az containerapp create -n "$APP" -g "$RG" --environment "$ENV" \
  --image mcr.microsoft.com/k8se/quickstart:latest --target-port 8000 --ingress external \
  --system-assigned --min-replicas 0 --max-replicas 2 -o none
APP_MI=$(az containerapp show -n "$APP" -g "$RG" --query identity.principalId -o tsv)
ACR_ID=$(az acr show -n "$ACR" --query id -o tsv)
az role assignment create --assignee-object-id "$APP_MI" --assignee-principal-type ServicePrincipal --role AcrPull --scope "$ACR_ID" -o none
az role assignment create --assignee-object-id "$APP_MI" --assignee-principal-type ServicePrincipal --role "Cognitive Services OpenAI User" --scope "$OPENAI_ID" -o none
az role assignment create --assignee-object-id "$APP_MI" --assignee-principal-type ServicePrincipal --role "Search Index Data Reader" --scope "$SEARCH_ID" -o none
echo "   waiting 60s for role assignments to propagate"; sleep 60
az containerapp registry set -n "$APP" -g "$RG" --server "${ACR}.azurecr.io" --identity system -o none
az containerapp secret set -n "$APP" -g "$RG" --secrets "api-key=$API_KEY" "appi-cs=$APPI_CS" -o none
az containerapp update -n "$APP" -g "$RG" --image "${ACR}.azurecr.io/rag-api:v1" \
  --set-env-vars RAG_BACKEND=azure API_KEY=secretref:api-key APPLICATIONINSIGHTS_CONNECTION_STRING=secretref:appi-cs \
    AZURE_OPENAI_ENDPOINT="$OPENAI_ENDPOINT" AZURE_OPENAI_CHAT_DEPLOYMENT="$CHAT_MODEL" \
    AZURE_OPENAI_EMBED_DEPLOYMENT="$EMBED_MODEL" AZURE_SEARCH_ENDPOINT="$SEARCH_ENDPOINT" AZURE_SEARCH_INDEX="$INDEX" -o none

URL="https://$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
cat <<OUT

Done. Save these:
  RG=$RG  ACR=$ACR  APP=$APP
  API URL:            $URL
  AZURE_OPENAI_ENDPOINT=$OPENAI_ENDPOINT
  AZURE_SEARCH_ENDPOINT=$SEARCH_ENDPOINT

Next: ingest documents from your laptop (see README, "Run on Azure"), then
  curl -X POST $URL/query -H "x-api-key: \$API_KEY" -H "content-type: application/json" -d '{"query":"..."}'
Tear down everything:  az group delete -n $RG --yes --no-wait
OUT
