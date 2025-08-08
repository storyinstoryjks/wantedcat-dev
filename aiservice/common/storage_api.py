from azure.storage.blob import BlobServiceClient, BlobClient, ContainerClient
import os

def access_azure(container_name):
    ''' Azure Blob Storage의 특정 Container 접근 함수 '''

    # 계정 정보
    connection_string = "DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net"

    # 클라이언트 초기화
    blob_service_client = BlobServiceClient.from_connection_string(connection_string)
    container_client = ""

    # 컨테이너가 없다면 생성
    try:
        container_client = blob_service_client.create_container(container_name)
        print(f"[storage_api.py : access_azure] 컨테이너 생성 : {container_name}")
    except Exception:
        container_client = blob_service_client.get_container_client(container_name)
        print(f"[storage_api.py : access_azure] 컨테이너 존재 : {container_name}")
    
    if container_client=="":
        print(f"[ERROR] [storage_api.py : access_azure] Blob Storage 컨테이너 연결 오류 발생")
        return False, ""
    
    return True, container_client