# AI Incident Copilot - Cloud Architecture

## 1. Existing Architecture

- FastAPI and LangGraph application.
- Local Ollama inference and embeddings.
- SQLite incident and approval persistence.
- Persistent ChromaDB vector storage.
- Hardened Docker container with non-root execution.
- Read-only filesystem and isolated networking.
- Level 3 regression baseline: 8,442 passed, 2 expected failures.
- Seventeen local inference endpoint references across five source files.

## 2. Cloud Deployment Requirements

### Functional Requirements

- Preserve incident management and investigation workflows.
- Support existing RAG, memory and multi-agent capabilities.
- Preserve human approval and evidence validation.
- Maintain persistent database and vector storage.
- Preserve trusted local STDIO MCP functionality.

### Security Requirements

- Keep model inference endpoints private.
- Preserve model endpoint validation and admission controls.
- Use secure credential injection and least-privilege access.
- Prevent unauthorized public API exposure.
- Preserve container security controls.

### Reliability Requirements

- Maintain persistent state across container restarts.
- Support health and dependency readiness checks.
- Preserve concurrency limits and execution deadlines.
- Define backup, recovery and rollback procedures.
- Retain existing evaluation and regression gates.

### Resource and Cost Requirements

- Prioritize free local development tools.
- Support an 8 GB ARM64 development environment.
- Begin with a single application replica.
- Avoid paid cloud provisioning without explicit approval.
- Validate resource requirements before cloud deployment.

## 3. Deployment Constraints

- Existing inference checks require localhost connectivity.
- Current Compose networking is intentionally isolated.
- Distributed database and replica coordination are not yet validated.
- Independent AI quality verification remains pending.
- Production release is not authorized.

Cloud architecture design and deployment remain separate from
production AI quality acceptance.

## 4. Cloud Provider Selection

Selected reference provider: Microsoft Azure.

Deployment approach: Linux virtual machine-based architecture.

### Azure Service Mapping

| Requirement | Azure Service |
|---|---|
| Application and model compute | Azure Virtual Machines |
| Persistent storage | Azure Managed Disks |
| Private networking | Azure Virtual Network |
| Network access control | Network Security Groups |
| Identity and permissions | Microsoft Entra ID, Azure RBAC and Managed Identities |
| Credential management | Azure Key Vault |
| Monitoring and logging | Azure Monitor and Log Analytics |
| Backup and recovery | Azure Backup, disk snapshots and Blob Storage |

### Architecture Decision

- Begin with a single Linux virtual machine.
- Preserve local Ollama inference and endpoint security controls.
- Retain SQLite and ChromaDB persistent storage.
- Select compute capacity using measured resource requirements.
- Prevent unauthorized public API and inference access.
- Validate infrastructure locally before Azure provisioning.
- Avoid paid Azure resources without explicit approval.

### Decision Status

Reference cloud provider: Azure.
Cloud resources provisioned: None.
Cloud deployment validation: Pending.

## 5. Target Azure Architecture

```mermaid
flowchart TD
    USER["Authorized Administrator"]
    subgraph VNET["Azure Virtual Network"]
        NSG["Network Security Group"]
        subgraph VM["Azure Linux Virtual Machine"]
            subgraph SHARED["Shared Container Network Namespace"]
                API["FastAPI and LangGraph"]
                LLM["Ollama"]
                API -->|"localhost:11434"| LLM
            end
            DISK["Managed Disk - Persistent Application Data"]
            API --> DISK
        end
        NSG --> VM
    end
    USER -->|"Controlled private access"| NSG
    KV["Azure Key Vault"] -->|"Secure secret delivery"| VM
    VM --> MON["Azure Monitor"]
    DISK --> BACKUP["Backup and Recovery"]
```

### Compute Architecture

- Single Azure Linux virtual machine.
- Separate API and Ollama containers sharing a network namespace.
- Preserve the existing localhost inference endpoint.
- Bind Ollama to loopback and do not publish port 11434.
- Restrict API access to an approved private access path.
- Retain the existing isolated deployment configuration.

### Storage Architecture

- Attach persistent Azure Managed Disk storage.
- Mount application data at /app/data.
- Preserve SQLite incident records, approval checkpoints and ChromaDB.
- Retain single-instance database ownership initially.
- Keep model storage separate from incident data.

### Security Architecture

- No public API or Ollama endpoint.
- Maintain non-root API execution and filesystem protections.
- Use Azure Key Vault and least-privilege Managed Identity.
- Deliver application credentials through protected secret files.
- Restrict container access to cloud identity endpoints.
- Validate networking and secret boundaries before deployment.

### Design Limitations

- Shared networking changes the current isolation boundary.
- This design requires positive and negative connectivity tests.
- Single-instance deployment does not provide high availability.
- Cloud deployment and production quality approval remain pending.

### Status

Target architecture designed.
Implementation validation: Pending.
Azure resources provisioned: None.

## 6. Network, Storage and Security Design

### Network Design

- Deploy the VM within a private Azure subnet.
- Do not assign a public IP address to the application VM.
- Deny unsolicited inbound traffic using explicit NSG rules.
- Permit administration only through an approved private access path.
- Publish API port 8000 on VM loopback only in the proposed Compose profile.
- Bind Ollama port 11434 to shared namespace loopback.
- Never publish Ollama port 11434.
- Restrict runtime network egress and cloud identity endpoint access.
- Preserve the original network-isolated Compose configuration.

### Persistent Storage Design

- Attach a dedicated Azure Managed Disk for application data.
- Proposed VM mount: /mnt/incident-data.
- Map application data to /app/data inside the API container.
- Preserve ownership compatibility with UID/GID 10001.
- Fail deployment if the persistent disk is not mounted correctly.
- Maintain single-instance ownership of SQLite and ChromaDB.
- Store Ollama model files separately from incident data.
- Require consistent database backups before recovery operations.

### Identity and Secret Management

- Use a VM Managed Identity for authorized Azure service access.
- Apply least-privilege Azure RBAC permissions.
- Retrieve approved credentials from Azure Key Vault through the deployment layer.
- Preserve read-only application secret-file injection.
- Never commit credentials to GitHub or embed them in container images.
- Prevent secret exposure through application logs and diagnostics.

### Container Security

- Preserve non-root API execution.
- Preserve read-only root filesystem protections.
- Drop unnecessary Linux capabilities.
- Avoid privileged containers and host network mode.
- Keep model storage and application secret mounts separate.

### Required Validation

- API-to-Ollama connectivity succeeds through localhost.
- Unauthorized API and Ollama access is rejected.
- Persistent data survives container restart.
- Missing persistent storage blocks deployment.
- Secret files are protected and usable by the intended process only.
- Container security restrictions remain effective.

Status: Designed, runtime validation pending.

## 7. Availability and Disaster Recovery

### Availability Strategy

- Begin with single-instance deployment.
- Distinguish application liveness from dependency readiness.
- Detect API, Ollama and storage failures.
- Use bounded restart and recovery mechanisms.
- Report degraded service when required dependencies are unavailable.
- Single-instance architecture does not guarantee high availability.

### Recovery Objectives

- Target RPO: 24 hours.
- Target RTO: 2 hours.
- These are provisional design targets requiring recovery testing.

### Backup Strategy

- Back up the incident and approval checkpoint databases.
- Back up the persistent ChromaDB collection.
- Coordinate backups across application state components.
- Quiesce writes or use an application-consistent backup procedure.
- Store protected backup copies separately from the application disk.
- Proposed daily backup frequency and seven-day retention.
- Preserve model identifiers, image digests and deployment configuration.
- Do not include plaintext credentials in backup artifacts.

### Recovery Strategy

- Restore data into an isolated recovery environment.
- Validate SQLite database integrity.
- Verify ChromaDB collections and indexed document availability.
- Verify approval checkpoint recovery.
- Restore approved model versions and secure configuration.
- Validate API, retrieval and model inference functionality.
- Measure actual recovery time and data loss.

### Rollback Strategy

- Preserve the previous validated application image.
- Maintain versioned infrastructure and deployment configuration.
- Verify database compatibility before application rollback.
- Recover credentials from the approved secret-management source.
- Require validation before restoring service access.

### Disaster Scenarios

| Scenario | Proposed Recovery |
|---|---|
| API container failure | Controlled restart and health verification |
| Ollama unavailable | Degraded status and bounded failure handling |
| VM failure | Recreate infrastructure and restore persistent data |
| Disk failure | Restore from a validated backup |
| Invalid application release | Roll back to compatible validated image |
| Credential compromise | Revoke and rotate affected credentials |

Status: Recovery design complete; implementation and recovery drills pending.

## 8. Architecture Validation and Closure

- Architecture documentation validation: 14/14 passed.
- All seven design phases completed.
- Level 3 baseline and existing source code preserved.
- Cloud resources provisioned: None.
- Live Azure deployment validation: Pending.
- Disaster recovery drills: Pending.
- Production release authorization: Not established.

Level 4.1 cloud architecture design: COMPLETE.
