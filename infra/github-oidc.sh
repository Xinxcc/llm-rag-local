#!/usr/bin/env bash
# Let GitHub Actions deploy to Azure without any stored Azure secret (OpenID Connect federation).
#   RG=rg-rag-azure GH_REPO=<owner>/<repo> bash infra/github-oidc.sh
set -euo pipefail
: "${RG:?set RG}" "${GH_REPO:?set GH_REPO, e.g. myname/llm-rag-local}"

APP_ID=$(az ad app create --display-name "gh-deploy-${GH_REPO//\//-}" --query appId -o tsv)
az ad sp create --id "$APP_ID" -o none || true
az ad app federated-credential create --id "$APP_ID" --parameters "{
  \"name\": \"main-branch\",
  \"issuer\": \"https://token.actions.githubusercontent.com\",
  \"subject\": \"repo:${GH_REPO}:ref:refs/heads/main\",
  \"audiences\": [\"api://AzureADTokenExchange\"]
}" -o none
RG_ID=$(az group show -n "$RG" --query id -o tsv)
SP_ID=$(az ad sp show --id "$APP_ID" --query id -o tsv)
# Contributor on this one resource group only: enough for `az acr build` and `az containerapp update`.
az role assignment create --assignee-object-id "$SP_ID" --assignee-principal-type ServicePrincipal --role Contributor --scope "$RG_ID" -o none

cat <<OUT
Add these as GitHub repository *variables* (Settings > Secrets and variables > Actions > Variables):
  AZURE_CLIENT_ID=$APP_ID
  AZURE_TENANT_ID=$(az account show --query tenantId -o tsv)
  AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
  RG=$RG   ACR=<from deploy.sh output>   APP=<from deploy.sh output>
And one repository *secret*:  RAG_API_KEY=<the API_KEY you deployed with>
OUT
