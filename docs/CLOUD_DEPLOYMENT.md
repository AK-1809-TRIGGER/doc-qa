# Cloud deployment preparation — AWS ECS/Fargate and Google Cloud Run

**Status: local implementation and tests only.** No AWS or GCP account, live cloud service, image registry, secret, purchase or production workload has been created for this project. This guide is a deployment plan, not a claim of deployment experience.

## 1. Common architecture and safeguards

```text
Authorized client
   │ HTTPS / approved private network
   ▼
Cloud Run IAM gate OR ECS private network (private subnets + security groups)
   │ + X-DocQA-Token (from a cloud secret, not a committed configuration)
   ▼
One non-root Python container
   /health → process probe, no sensitive data
   /query  → bounded JSON text → TF-IDF/LSA → cited evidence
                  │
                  ├─ no persistent document storage
                  ├─ no hosted model/API calls
                  └─ no payload/API-token logging by application
```

| Control | Configured behavior |
|---|---|
| Runtime | Linux/amd64 container; UID/GID 10001; one Uvicorn worker |
| Ports | `serve.py` uses platform `PORT`; container binds to 0.0.0.0; local server to 127.0.0.1 |
| Access | Docker starts in protected mode; fails startup without a 32–512 byte token. Local-only loopback mode rejects non-loopback clients; proxy headers are disabled |
| Input | JSON only; no compressed bodies; at most 256 KiB body, 60,000 document characters, 2,000 question characters, 128 chunks, 20 retrieved hits |
| Load | One active retrieval per instance, 429/Retry-After when busy, bounded server concurrency and keep-alive; input read deadline 10 seconds. Numerical libraries use one thread in the image |
| Privacy | Validation errors do not echo private input; no-store responses; API docs disabled in protected mode; Uvicorn access log disabled. Platform request metadata can still be logged |
| Secrets | `DOCQA_API_TOKEN` injected at runtime via secret manager, never built into the image; no Groq credentials or SDK required in container |
| Health | `/health` returns only process status and requires no app token for platform probes |

The API is stateless and does not accept file uploads. The CLI still parses PDFs locally, and Groq generation remains a separate explicit opt-in. This design avoids exposing a sensitive document-to-LLM endpoint accidentally. A shared token is adequate only as a demo defense-in-depth control; production requires per-user identity/authorization, token rotation/audit and measured abuse protection. Request limits are not a formal denial-of-service guarantee; platform timeout may return before a CPU operation has stopped.

### Local protected smoke test (no cloud account)

Use an ephemeral token and fictional sample only:

```bash
export DOCQA_API_MODE=protected
export DOCQA_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
PORT=8080 python serve.py
```

From another terminal where you securely set the same token:

```bash
PORT=8080 python healthcheck.py
curl -i http://127.0.0.1:8080/health
curl -i -X POST http://127.0.0.1:8080/query \
  -H 'Content-Type: application/json' -d '{"document":"fictional data","question":"data"}'
# Expect 401 without token.
curl -i -X POST http://127.0.0.1:8080/query \
  -H "X-DocQA-Token: $DOCQA_API_TOKEN" -H 'Content-Type: application/json' \
  -d '{"document":"Annual membership costs 300 rupees.","question":"membership costs"}'
# Expect 200 and evidence citation p1:c1.
```

For local Docker (if installed), bind the host's loopback only:

```bash
docker build -t docqa:local .
docker run --rm --read-only --memory=1g --cpus=1 \
  -p 127.0.0.1:8000:8000 --env DOCQA_API_TOKEN docqa:local
```

Pass the actual temporary token through the environment privately; don't paste it into the command, image, repo or logs. Clean up the stopped local image/container if needed; exit the token environment once done.

## 2. AWS — Amazon ECR → ECS Fargate

This option demonstrates a managed container task without managing a VM. It intentionally does not create a public load balancer or expose a public task address.

### Prerequisites and cost gate

Use a dedicated sandbox AWS account/region and AWS CLI v2 authenticated with temporary credentials. Confirm billing, quotas, existing private networking and permissions with your administrator. Fargate tasks are billable while running even when idle; ECR images, CloudWatch logs, Secrets Manager and VPC endpoints/NAT can also accrue costs. Review [Fargate pricing](https://aws.amazon.com/fargate/pricing/) and [AWS Pricing Calculator](https://calculator.aws/) before creating anything. A budget alert is not a spending limit.

You need:
- Two suitable private subnets and a security group with inbound TCP 8000 **only** from your authorized private client security group (never 0.0.0.0/0).
- Private egress for ECR image pulls and runtime service operations (approved NAT or VPC endpoints: ECR API/DKR, S3 gateway, CloudWatch Logs and Secrets Manager; configure private DNS and endpoint security groups). No internet egress is needed for retrieval itself.
- ECS task execution role trusted by ecs-tasks.amazonaws.com, with ECR pull and CloudWatch logs permissions (appropriate managed or scoped policy), plus Secrets Manager access to one exact secret ARN (KMS decrypt only if required). The deployment principal needs permission to pass this role; the application itself needs no AWS API task role.
- A Secrets Manager secret containing a generated 32–512 byte opaque API token as **plain secret text**, not a JSON object. Use the console or approved secret provisioning; never expose the value in task JSON, shell history or shared output.

### Build and push a uniquely tagged image

Run these only after approval in your own authorized sandbox. The example identifies resources by a dedicated name; replace names/region to avoid collisions.

```bash
export AWS_DEFAULT_REGION=ap-south-1
ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="$ACCOUNT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com"
TAG="$(git rev-parse --short HEAD)"
aws ecr create-repository --repository-name docqa \
  --image-tag-mutability IMMUTABLE --image-scanning-configuration scanOnPush=true
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
docker buildx build --platform linux/amd64 --load -t "$REGISTRY/docqa:$TAG" .
docker push "$REGISTRY/docqa:$TAG"
DIGEST="$(aws ecr describe-images --repository-name docqa --image-ids imageTag="$TAG" \
  --query 'imageDetails[0].imageDigest' --output text)"
export DOCQA_IMAGE="$REGISTRY/docqa@$DIGEST"
```

### Register task and start a private service

The checked-in [task template](../deploy/aws/task-definition.template.json) requests 0.5 vCPU / 1 GiB RAM, reads the prepared token secret and contains both CloudWatch logging and ECS container health checks. These resource sizes are starting estimates, not tested performance claims. ECS requires its own task healthcheck even when the Docker image contains one.

```bash
export EXECUTION_ROLE_ARN='REPLACE_WITH_APPROVED_ROLE_ARN'
export SECRET_ARN='REPLACE_WITH_EXACT_SECRET_ARN'
SUBNET_A='REPLACE_WITH_PRIVATE_SUBNET_ID'
SUBNET_B='REPLACE_WITH_PRIVATE_SUBNET_ID'
SECURITY_GROUP='REPLACE_WITH_RESTRICTED_SECURITY_GROUP_ID'

aws logs create-log-group --log-group-name /ecs/docqa
aws logs put-retention-policy --log-group-name /ecs/docqa --retention-in-days 7
aws ecs create-cluster --cluster-name docqa-cluster

python deploy/aws/render_task.py > deploy/aws/task-definition.rendered.json
TASK_DEF="$(aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definition.rendered.json \
  --query taskDefinition.taskDefinitionArn --output text)"
aws ecs create-service --cluster docqa-cluster --service-name docqa-service \
  --task-definition "$TASK_DEF" --desired-count 1 --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNET_A,$SUBNET_B],securityGroups=[$SECURITY_GROUP],assignPublicIp=DISABLED}" \
  --deployment-configuration "deploymentCircuitBreaker={enable=true,rollback=true}"
aws ecs wait services-stable --cluster docqa-cluster --services docqa-service
aws ecs describe-services --cluster docqa-cluster --services docqa-service \
  --query 'services[0].{running:runningCount,desired:desiredCount,events:events[0:3]}'
aws ecs list-tasks --cluster docqa-cluster --service-name docqa-service
```

Inspect the task's private address with ECS networking details. Reach that address only from an authorized VPC client (VPN/private network). The direct private-IP demo is a disposable lab: the task address changes on replacement, and plain HTTP has no TLS. Use only fictional test data on that private connection. For a real service, put an internal HTTPS ALB with private DNS and restricted security groups in front, terminate TLS appropriately, plan access logs and configure stable service discovery/targets. The supplied guide deliberately does not provision that networking stack.

Verify from the authorized private client: `GET /health` should return 200; `POST /query` without token should return 401; same request with the token should return evidence. Check ECS service events and CloudWatch logs for task and health-check state without printing secrets, document text or the task environment.

### Cleanup (only resources you created for this lab)

Scale to zero as soon as the smoke test ends, then delete the service and cluster. Confirm the task count is zero before deleting lab registry/logs/secret, and do not delete shared subnets, roles, endpoints or existing data.

```bash
aws ecs update-service --cluster docqa-cluster --service docqa-service --desired-count 0
aws ecs wait services-stable --cluster docqa-cluster --services docqa-service
aws ecs delete-service --cluster docqa-cluster --service docqa-service
aws ecs wait services-inactive --cluster docqa-cluster --services docqa-service
aws ecs deregister-task-definition --task-definition "$TASK_DEF"
aws ecs delete-cluster --cluster docqa-cluster
```

Review/delete only lab ECR images/repo, log group, secret (use normal recovery window), dedicated role and any lab-specific VPC endpoints/NAT/load balancer where no longer needed. Do not use forced deletion on shared resources. Check billing after cleanup because retained resources can still cost money.

Official references: [ECR push/lifecycle](https://docs.aws.amazon.com/AmazonECR/latest/userguide/getting-started-cli.html), [Fargate CLI](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ECS_AWSCLI_Fargate.html), [networking](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-task-networking.html), [ECR VPC endpoints](https://docs.aws.amazon.com/AmazonECR/latest/userguide/vpc-endpoints.html), [task execution role](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_execution_IAM_role.html), [Secrets Manager injection](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/secrets-envvar-secrets-manager.html), [task health checks](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/healthcheck.html).

## 3. Google Cloud — Artifact Registry → Cloud Run

This option demonstrates scale-to-zero, an IAM-authorized HTTPS service and a private secret-managed application. The example URL is internet-reachable but requires IAM authentication plus the application token; it is **not anonymous or network-private**. For a network-private workload, use internal ingress and a compatible approved caller/network architecture.

### Prerequisites and cost gate

An authorized sandbox GCP project with billing enabled, Google Cloud CLI, Docker buildx, and appropriate deployment/IAM permissions. Review [Cloud Run pricing](https://cloud.google.com/run/pricing) and [Google Cloud pricing calculator](https://cloud.google.com/products/calculator). Minimum instances = 0 and service maximum instances = 1 constrain typical compute usage but aren't absolute billing limits. Artifact Registry storage, secrets, logs, egress and requests can still incur charges, even when some compute usage fits a free tier.

Create a dedicated service account with the secret accessor permission on the one API token secret. Use the console or approved secret manager process to generate and store an opaque token (secret named docqa-api-token; plain text). Pin its version. The deploying principal needs suitable Artifact Registry/Cloud Run permissions and Service Account User permission on the runtime service account. Avoid long-lived account keys.

### Build and push

```bash
PROJECT='REPLACE_WITH_SANDBOX_PROJECT_ID'
REGION='asia-south1'
REPO='docqa'
SERVICE='docqa'
REPOSITORY="$REGION-docker.pkg.dev/$PROJECT/$REPO"
TAG="$(git rev-parse --short HEAD)"
IMAGE="$REPOSITORY/docqa:$TAG"
RUNTIME_SA="docqa-runtime@$PROJECT.iam.gserviceaccount.com"

gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com --project="$PROJECT"
gcloud artifacts repositories create "$REPO" --project="$PROJECT" \
  --repository-format=docker --location="$REGION" --immutable-tags
gcloud auth configure-docker "$REGION-docker.pkg.dev"
docker buildx build --platform linux/amd64 --load -t "$IMAGE" .
docker push "$IMAGE"

gcloud iam service-accounts create docqa-runtime --project="$PROJECT"
gcloud secrets add-iam-policy-binding docqa-api-token --project="$PROJECT" \
  --member="serviceAccount:$RUNTIME_SA" --role=roles/secretmanager.secretAccessor
```

### Deploy an authenticated service

Use a fresh dedicated name; do not repurpose an existing public service. On Cloud Run, the platform injects PORT=8080 and routes HTTPS to the container's HTTP listener. The same image also works with port 8000 for ECS.

```bash
# Replace the version number if the approved secret is a different version.
gcloud run deploy "$SERVICE" --project="$PROJECT" --region="$REGION" --image="$IMAGE" \
  --no-allow-unauthenticated --invoker-iam-check --ingress=all \
  --service-account="$RUNTIME_SA" --port=8080 \
  --cpu=1 --memory=1Gi --concurrency=1 --timeout=30s --min=0 --max=1 \
  --set-env-vars=DOCQA_API_MODE=protected \
  --set-secrets=DOCQA_API_TOKEN=docqa-api-token:1 \
  --startup-probe=httpGet.path=/health,httpGet.port=8080,initialDelaySeconds=0,timeoutSeconds=3,periodSeconds=5,failureThreshold=6 \
  --liveness-probe=httpGet.path=/health,httpGet.port=8080,initialDelaySeconds=0,timeoutSeconds=3,periodSeconds=15,failureThreshold=3

gcloud run services add-iam-policy-binding "$SERVICE" --project="$PROJECT" --region="$REGION" \
  --member='user:REPLACE_WITH_AUTHORIZED_EMAIL' --role=roles/run.invoker
gcloud run services get-iam-policy "$SERVICE" --project="$PROJECT" --region="$REGION"
URL="$(gcloud run services describe "$SERVICE" --project="$PROJECT" --region="$REGION" --format='value(status.url)')"
```

Check that neither allUsers nor allAuthenticatedUsers has invoker access. Test only with fictional text. No credentials: platform denies. IAM ID token but missing/wrong X-DocQA-Token: app returns 401. IAM ID token plus correct token: app returns 200 and evidence. Use the active authorized gcloud user for a development smoke test:

```bash
curl -i "$URL/health" # expect platform denial (401/403)
curl -i "$URL/health" -H "Authorization: Bearer $(gcloud auth print-identity-token)"
curl -i -X POST "$URL/query" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  -H "X-DocQA-Token: $DOCQA_API_TOKEN" -H 'Content-Type: application/json' \
  -d '{"document":"Annual membership costs 300 rupees.","question":"membership costs"}'
```

The token in the app header should be available only in the authorized caller's process. Do not log commands with shell tracing or print token values. For service-to-service production, use service identity and audience-bound ID tokens instead of personal gcloud credentials.

### Cleanup

Delete the dedicated Cloud Run service after the lab. Review and remove only the lab's registry images/repository, secret versions/secret and service identity if not in use elsewhere. Retained images, enabled resources and logs may still accrue costs.

```bash
gcloud run services delete "$SERVICE" --project="$PROJECT" --region="$REGION"
gcloud run services list --project="$PROJECT" --region="$REGION"
```

Official references: [Artifact Registry push/pull](https://docs.cloud.google.com/artifact-registry/docs/docker/pushing-and-pulling), [Cloud Run deploy](https://docs.cloud.google.com/run/docs/deploying), [container contract](https://docs.cloud.google.com/run/docs/container-contract), [CLI flags](https://docs.cloud.google.com/sdk/gcloud/reference/run/deploy), [IAM invocation](https://docs.cloud.google.com/run/docs/authenticating/developers), [service identities](https://docs.cloud.google.com/run/docs/configuring/services/service-identity), [secrets](https://docs.cloud.google.com/run/docs/configuring/services/secrets), [health probes](https://docs.cloud.google.com/run/docs/configuring/healthchecks).

## 4. What still needs validation before production

- Build and scan the image; pin reviewed dependency/base-image versions; check cloud architecture and memory/latency under the intended workload.
- For AWS, test internal TLS gateway/access architecture, target health and replacement. For GCP, test IAM/token failure and authorized smoke. Neither cloud path is currently executed.
- Measure p50/p95 latency, error rates and actual costs using a synthetic load. Do not put synthetic eval scores or extrapolations forward as cloud SLA metrics.
- Add per-user authentication/authorization, secret rotation procedures, abuse protection, alerting, privacy-reviewed operational logging and separate security review.
- Configure least-privilege identity and automated deployment only after reviewing the hosting account permissions. No CI cloud credentials or auto-deploy are included.
