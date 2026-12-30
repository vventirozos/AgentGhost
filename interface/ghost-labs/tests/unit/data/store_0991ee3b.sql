BEGIN TRANSACTION;
CREATE TABLE anon_volumes (name TEXT PRIMARY KEY, lab_id TEXT, member TEXT, at REAL);
CREATE TABLE archives (
  lineage TEXT, app TEXT, ts REAL, path TEXT, requirements_json TEXT, data_seed_json TEXT
);
INSERT INTO "archives" VALUES('kos','chess',1798616967.180846,'/var/lib/ghost-labs/archives/kos/chess/1798616967180-64105c96.tgz','{}','[]');
CREATE TABLE backups (
  backup_id TEXT PRIMARY KEY, lineage TEXT, app TEXT, member TEXT, ts REAL, path TEXT, kind TEXT
);
CREATE TABLE destroyed (
  lab_id TEXT PRIMARY KEY, at REAL, reason TEXT, by TEXT, owner TEXT
);
CREATE TABLE job_starts (job_id TEXT PRIMARY KEY, lab_id TEXT, container_started TEXT);
CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY, lab_id TEXT, member TEXT, cmd TEXT,
  started_at REAL, ended_at REAL, state TEXT, exit_code INTEGER
);
CREATE TABLE labs (
  lab_id TEXT PRIMARY KEY,
  template TEXT, label TEXT, state TEXT,
  owner TEXT, origin TEXT, lineage TEXT, lifetime TEXT, purpose TEXT,
  ttl_class TEXT, ttl_idle_s INTEGER, ttl_max_s INTEGER,
  egress TEXT, subnet TEXT,
  created_at REAL, last_used_at REAL, last_owner_use_at REAL,
  retire_at REAL,
  spec_json TEXT, readiness_json TEXT, app_json TEXT, agent_api_url TEXT, lan INTEGER DEFAULT 0,
  pool TEXT DEFAULT ''
);
INSERT INTO "labs" VALUES('lab_web','t','','ready','project:kos','owner','kos','kept','','adhoc',0,0,'none','10.89.9.0/24',1798616967.178679,1798616967.178679,1798616967.178679,NULL,'{"egress": "none", "members": [{"cap_add": [], "cpus": 1.0, "image": "ghost-lab/base:1", "mem_mb": 512, "name": "m1", "ports": [8080]}], "readiness": null}','{}','{"answered_at": 1798616967.179615, "backup": null, "build": null, "cmd": "python3 app.py", "crash_times": [], "cron": [], "data": "shared", "data_seed": [], "fails": 0, "health": {"http": "/", "tcp": true}, "host_port": 20000, "lan": false, "lan_url": null, "last_backup_at": 0, "last_backup_attempt_at": 0, "last_error": null, "last_probe_at": null, "lease_key": "kos/chess", "lineage": "kos", "member": "m1", "mounted": true, "name": "chess", "name_state": "pending", "name_url": null, "next_restart_at": null, "port": 8080, "published_tcp": false, "restarts": 0, "secrets": [], "service": false, "started_at": 1798600000.0, "state": "up", "subdir": "", "url": "https://disorder.tail1234.ts.net:20000/", "wait_for": "", "watch": [], "workdir": "/app"}',NULL,0,'');
INSERT INTO "labs" VALUES('lab_db','t','','ready','project:kos','owner','kos','kept','','adhoc',0,0,'none','10.89.10.0/24',1798616967.179754,1798616967.179754,1798616967.179754,NULL,'{"egress": "none", "members": [{"cap_add": [], "cpus": 1.0, "image": "ghost-lab/base:1", "mem_mb": 512, "name": "m1", "ports": [5432]}], "readiness": null}','{}','{"address": "disorder.tail1234.ts.net:20001", "answered_at": 1798616967.1805818, "backup": null, "build": null, "cmd": "python3 app.py", "crash_times": [], "cron": [], "data": "shared", "data_seed": [], "fails": 0, "health": {"tcp": 5432}, "host_port": 20001, "lan": false, "lan_url": null, "last_backup_at": 0, "last_backup_attempt_at": 0, "last_error": null, "last_probe_at": null, "lease_key": "kos/ledger", "lineage": "kos", "member": "m1", "mounted": true, "name": "ledger", "name_state": null, "name_url": null, "next_restart_at": null, "port": 5432, "published_tcp": true, "restarts": 0, "secrets": [], "service": false, "started_at": 1798600000.0, "state": "up", "subdir": "", "url": null, "wait_for": "", "watch": [], "workdir": "/app"}',NULL,0,'');
INSERT INTO "labs" VALUES('lab_try','t','','ready','conversation:c1','owner','','disposable','','adhoc',14400,86400,'none','10.89.9.0/24',1798616967.1810508,1798616967.1810508,1798616967.1810508,NULL,'{}','{}',NULL,NULL,0,'');
CREATE TABLE members (
  lab_id TEXT, name TEXT, ip TEXT, image TEXT, mem_mb INTEGER, cpus REAL,
  cap_add TEXT, ports_json TEXT, isolated INTEGER DEFAULT 0,
  PRIMARY KEY (lab_id, name)
);
INSERT INTO "members" VALUES('lab_web','m1','10.89.9.10','ghost-lab/base:1',512,1.0,'[]','[]',0);
INSERT INTO "members" VALUES('lab_db','m1','10.89.10.10','ghost-lab/base:1',512,1.0,'[]','[]',0);
INSERT INTO "members" VALUES('lab_try','m1','10.89.9.10','ghost-lab/base:1',512,1.0,'[]','[]',0);
CREATE TABLE ports (
  port INTEGER PRIMARY KEY, lab_id TEXT, member TEXT, cport INTEGER,
  lease_key TEXT, lan INTEGER DEFAULT 0
);
INSERT INTO "ports" VALUES(20000,'lab_web','m1',8080,'kos/chess',0);
INSERT INTO "ports" VALUES(20001,'lab_db','m1',5432,'kos/ledger',0);
CREATE TABLE previews (name TEXT PRIMARY KEY, url TEXT, project TEXT, at REAL);
CREATE TABLE probe_claims (kind TEXT, key TEXT, lab_id TEXT, at REAL, PRIMARY KEY (kind, key));
CREATE TABLE secrets (
  lineage TEXT, app TEXT, name TEXT, value TEXT,
  PRIMARY KEY (lineage, app, name)
);
CREATE TABLE subnets (subnet TEXT PRIMARY KEY, lab_id TEXT);
COMMIT;