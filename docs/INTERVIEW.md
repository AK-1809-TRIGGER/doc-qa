# Interview preparation — understand before listing a skill

The portfolio revision was assisted by AI. Walk through the code and run each command yourself before presenting the changes as your own experience. Describe the original project separately from the revision, without claiming ownership of the assisted additions until you understand and can explain them.

1. **What is RAG?** Retrieval selects evidence before generation. It does not fine-tune an LLM. Explain the two separately and why the default mode only shows evidence.
2. **What is TF-IDF?** Frequently occurring terms in a chunk are weighted relative to how common they are across chunks. Vectors are sparse. Cosine similarity measures direction rather than raw length.
3. **What is LSA?** Truncated SVD approximates the term-document matrix in lower dimensions. The result is dense vectors in a corpus-specific latent space. It is not a pretrained transformer embedding or FAISS.
4. **Why overlap and cite chunks?** Overlap reduces the chance that a local answer is split at a boundary. Page-aware IDs let a reader check the source. Changing overlap trades retrieval context for repeated text and storage.
5. **What did the benchmark show?** The ten-query synthetic fixture was deliberately small. Both methods returned the expected evidence for six of seven answerable questions; both withheld excerpts for two of three unanswerable cases. Explain the two failed queries and why the benchmark doesn't establish production accuracy.
6. **How do you handle hallucinations?** Abstain with no eligible evidence, use a grounded prompt, and validate citation IDs. These are guardrails, not semantic verification. Human evaluation and a held-out test set are next.
7. **How could it scale?** Persist a separate index per authorized corpus; use an embedding service or locally cached model, a vector index/database, and bounded request handling if measured scale requires it. None of those are implemented here.

Practice:
- Run the CLI demo and change top-k/threshold.
- Run the five commands under evaluation in the README and inspect per-query output.
- Start the API locally and send one successful and one out-of-vocabulary query.
- Read and explain `RetrievalIndex.search` before claiming understanding of sparse/dense retrieval.

## Cloud readiness (prepared, not actually deployed)

- **Why a stateless service?** Each request contains bounded fictional/sample text and computes the index for that request. The service holds no long-lived user document database; replicas can run independently. This simplicity trades performance for isolation.
- **Why ECS Fargate?** ECR stores an immutable image, ECS schedules a task according to its definition and Fargate manages the host. The task execution role retrieves images/secrets and emits logs; the app doesn't need an AWS API task role. The supplied service uses private subnets.
- **Why Cloud Run?** The same Linux container listens on the runtime PORT. Cloud Run can scale to zero and enforces IAM invocation. Artifact Registry stores the image and a dedicated runtime identity reads one secret.
- **Why two layers of access checks?** An app token rejects unexpected callers even inside the allowed network. Cloud Run IAM (or private ECS network) controls who can reach the application. The shared token is not a replacement for per-user authorization.
- **Why resource caps?** A large body or a tiny chunk stride can overload vector fitting. Enforce a 256 KiB body limit before parsing, max 128 chunks before vectorization, one in-flight index per process, and no sensitive request logging. Test rejects unknown tokens, oversized bodies, private validation echo and concurrent queries.
- **What's proven?** Local CLI/API and guard tests only. Docker build, cloud IAM policies, networking, real cloud deployment, remote performance/cost and reliability remain unverified. Do not claim AWS/GCP deployment on a résumé until you've actually performed and explained it.
