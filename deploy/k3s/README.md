# k3s 배포 (MySQL, ChromaDB)

| 서비스 | 클러스터 내부 주소 | 데이터 |
|---|---|---|
| MySQL 8.4 | `mysql:3306` (DB, 사용자: `ygofinder`) | 원본. **백업 필요** |
| ChromaDB 1.5.9 | `chroma:8000` | MySQL과 모델로 다시 만들 수 있음 |

둘 다 클러스터 안에서만 접근할 수 있습니다. 다른 namespace에서는 `mysql.ygofinder`처럼 부릅니다.

## 설치

저장소 루트에서 실행합니다. 비밀번호는 Git에 올리지 않고 Secret으로 직접 만듭니다.

```bash
kubectl create namespace ygofinder
kubectl -n ygofinder create secret generic mysql-secret \
  --from-literal=password='<앱 비밀번호>' \
  --from-literal=root-password='<root 비밀번호>'

kubectl apply -k deploy/k3s
kubectl -n ygofinder get pods,pvc
```

MySQL 비밀번호는 **처음 실행할 때만** 적용됩니다. 이후에는 Secret만 바꿔도 DB 비밀번호가 바뀌지 않습니다.

## 개발 PC에서 접속

```bash
kubectl -n ygofinder port-forward svc/mysql 3306:3306
kubectl -n ygofinder port-forward svc/chroma 8000:8000
```

## 백업

```bash
kubectl -n ygofinder exec mysql-0 -- sh -c \
  'MYSQL_PWD="$MYSQL_ROOT_PASSWORD" mysqldump -uroot --single-transaction ygofinder' > backup.sql
```

## 주의

- `local-path` 볼륨은 **노드 한 대의 디스크**에 저장됩니다. Pod는 그 노드에서만 실행되고, 노드 디스크가 고장 나면 데이터도 사라집니다.
- `kubectl delete -k deploy/k3s`는 볼륨을 남깁니다. **namespace나 PVC를 지우면 데이터도 삭제됩니다.**
- Chroma 이미지와 Python `chromadb-client`의 버전을 맞춥니다.
