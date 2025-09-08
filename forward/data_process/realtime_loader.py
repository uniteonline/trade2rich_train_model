#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
realtime_dataloader.py
~~~~~~~~~~~~~~~~~~~~~~
B 服务器实时拉取 A 服务器生成的 CSV（Google Drive 上传）并保存本地。

* Profile 默认设置为 "tft"。
* Config 路径默认设置为 "/home/ubuntu/autogluon/forward/config/config.yaml"。
* 不再通过命令行参数接收 profile 和 config_path。

示例 `config/config.yaml` (路径需符合新默认值):
```yaml
tft: # 确保这个 profile 存在于您的配置文件中
  server_url: "[https://a.example.com:8444](https://a.example.com:8444)"
  token_header_value: "kasaraexp@gmail.com"
  mins: 1281
  keep_rows: 576
  download_dir: "downloads"  # 下载文件存放的相对或绝对路径
  request_timeout: 30
  auth_dir: "auth"           # Google OAuth 凭证存放的相对或绝对路径

# 其他 profiles (如果存在) ...
```
依赖安装：
```bash
pip install pyyaml requests google-auth-oauthlib google-api-python-client
```
"""
from __future__ import annotations

import io
import os
import pathlib
import yaml # type: ignore
import requests # type: ignore
from typing import Optional, Dict, Any

# Google API
from google.oauth2.credentials import Credentials # type: ignore
from google.auth.transport.requests import Request as GoogleAuthRequest # type: ignore
from google_auth_oauthlib.flow import InstalledAppFlow # type: ignore
from googleapiclient.discovery import build # type: ignore
from googleapiclient.http import MediaIoBaseDownload # type: ignore

# ------------------ 常量 (Constants) ------------------
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
TOKEN_FILENAME = "token.json"  # Google OAuth token file name
CLIENT_SECRET_GLOB = "client_secret*.json" # Glob pattern for client secret file

# --- 新的默认值 (New Default Values) ---
DEFAULT_PROFILE_NAME = "tft"
DEFAULT_CONFIG_PATH = pathlib.Path("/home/ubuntu/autogluon/forward/config/config.yaml")


class RealTimeDataLoader:
    """
    根据 profile 自动读取配置并从服务器A请求生成CSV，
    然后从 Google Drive 下载该 CSV 到本地。
    (Automatically reads configuration based on a profile, requests CSV generation
    from Server A, and then downloads the CSV from Google Drive to a local path.)
    """

    # ------------------------------------------------------------------
    # 初始化 & 配置读取 (Initialization & Configuration Reading)
    # ------------------------------------------------------------------
    def __init__(self, profile: str = DEFAULT_PROFILE_NAME, config_path: str | os.PathLike = DEFAULT_CONFIG_PATH):
        """
        初始化 RealTimeDataLoader 实例。
        (Initializes the RealTimeDataLoader instance.)

        Parameters
        ----------
        profile : str, optional
            要在配置文件中使用的 profile 名称。默认为 DEFAULT_PROFILE_NAME ("tft")。
            (The name of the profile to use from the configuration file. Defaults to DEFAULT_PROFILE_NAME ("tft").)
        config_path : str | os.PathLike, optional
            配置文件的路径。默认为 DEFAULT_CONFIG_PATH。
            (The path to the configuration file. Defaults to DEFAULT_CONFIG_PATH.)

        Raises
        ------
        KeyError
            如果在配置文件中找不到指定的 profile。
            (If the specified profile is not found in the configuration file.)
        FileNotFoundError
            如果配置文件不存在。
            (If the configuration file does not exist.)
        ValueError
            如果配置文件格式不正确或关键配置项缺失。
            (If the configuration file format is incorrect or key configuration items are missing.)
        """
        print(f"[INIT] Initializing RealTimeDataLoader with profile: '{profile}' and config: '{config_path}'")
        cfg_all = self._load_yaml(config_path)
        if profile not in cfg_all:
            raise KeyError(f"Profile '{profile}' not found in configuration file: {config_path}")
        cfg: Dict[str, Any] = cfg_all[profile]

        # A 服务器请求相关 (Server A request related)
        self.server_url = str(cfg["server_url"]).rstrip("/")
        self.token_header_value = str(cfg["token_header_value"])
        self.mins = int(cfg.get("mins", 1281))
        self.keep_rows = int(cfg.get("keep_rows", 576))
        self.request_timeout = int(cfg.get("request_timeout", 600))

        # 本地目录 & OAuth (Local directories & OAuth)
        # download_dir 和 auth_dir 可以是相对路径或绝对路径
        # 如果是相对路径，它们将相对于脚本的当前工作目录
        base_path_for_relative_dirs = pathlib.Path.cwd() # Or use pathlib.Path(__file__).parent if you want it relative to script location

        self.download_dir = pathlib.Path(cfg.get("download_dir", "downloads"))
        if not self.download_dir.is_absolute():
            self.download_dir = base_path_for_relative_dirs / self.download_dir
        self.download_dir.mkdir(parents=True, exist_ok=True)

        self.auth_dir = pathlib.Path(cfg.get("auth_dir", "auth"))
        if not self.auth_dir.is_absolute():
            self.auth_dir = base_path_for_relative_dirs / self.auth_dir
        self.auth_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[INIT] Download directory set to: {self.download_dir.resolve()}")
        print(f"[INIT] Auth directory set to: {self.auth_dir.resolve()}")

        self._creds: Optional[Credentials] = None
        self._drive_service: Optional[Any] = None # For googleapiclient.discovery.Resource
        self.last_file_path: Optional[pathlib.Path] = None  # 保存最近一次下载 (Store the path of the last downloaded file)

    # ------------------------------------------------------------------
    # 公共方法 (Public Methods)
    # ------------------------------------------------------------------
    def fetch(self) -> str:
        """
        触发服务器A生成CSV，然后从Google Drive下载到本地。
        (Triggers Server A to generate a CSV, then downloads it from Google Drive to a local path.)

        Returns
        -------
        str
            下载后文件的绝对路径。
            (The absolute path of the downloaded file.)
        """
        print("[FETCH] Starting fetch process...")
        file_id = self._request_server_generate_csv()
        dest_path = self._download_from_drive(file_id)
        self.last_file_path = dest_path
        print(f"[FETCH] Fetch process completed. File at: {str(dest_path.resolve())}")
        return str(dest_path.resolve()) # Using resolve() for a canonical absolute path

    # ------------------------------------------------------------------
    # 私有——调用 A 服务器 (Private - Calling Server A)
    # ------------------------------------------------------------------
    def _request_server_generate_csv(self) -> str:
        """
        向服务器A发送请求以生成CSV文件并获取Google Drive文件ID。
        (Sends a request to Server A to generate the CSV file and get the Google Drive file ID.)

        Returns
        -------
        str
            生成的CSV文件在Google Drive上的文件ID。
            (The file ID of the generated CSV on Google Drive.)

        Raises
        ------
        requests.exceptions.RequestException
            如果网络请求失败。
            (If the network request fails.)
        ValueError
            如果服务器响应不包含 'drive_file_id'。
            (If the server response does not contain 'drive_file_id'.)
        """
        #endpoint = f"{self.server_url}/generate_csv"
        #params = {"mins": self.mins, "keep_rows": self.keep_rows}
        #测试使用
        endpoint = f"{self.server_url}/generate_csv_by_time"
        params = {"start": "2025-05-16 03:40:00","end": "2025-05-17 11:15:00","chunk_minutes": 2800000, "keep_rows": 8000}
        headers = {"token": self.token_header_value}
        
        print(f"[SERVER REQUEST] Requesting CSV generation from: {endpoint}")
        print(f"[SERVER REQUEST] Params: {params}")
        
        try:
            resp = requests.get(endpoint, params=params, headers=headers, timeout=self.request_timeout)
            resp.raise_for_status() # Raises HTTPError for bad responses (4XX or 5XX)
            data: Dict[str, Any] = resp.json()
            
            if "drive_file_id" not in data:
                raise ValueError(f"Server response JSON from {endpoint} does not contain 'drive_file_id'. Response: {data}")
            
            drive_file_id = str(data["drive_file_id"])
            print(f"[SERVER REQUEST] Successfully received Drive File ID: {drive_file_id}")
            return drive_file_id
        except requests.exceptions.HTTPError as e:
            print(f"[SERVER REQUEST ERROR] HTTP error occurred: {e} - Response: {e.response.text if e.response else 'No response'}")
            raise
        except requests.exceptions.RequestException as e:
            print(f"[SERVER REQUEST ERROR] Request exception occurred: {e}")
            raise
        except ValueError as e:
            print(f"[SERVER REQUEST ERROR] Value error in server response: {e}")
            raise


    # ------------------------------------------------------------------
    # 私有——Google Drive 下载 (Private - Google Drive Download)
    # ------------------------------------------------------------------
    def _download_from_drive(self, file_id: str) -> pathlib.Path:
        """
        从Google Drive下载具有给定文件ID的文件。
        (Downloads the file with the given file_id from Google Drive.)

        Parameters
        ----------
        file_id : str
            要下载的Google Drive文件的ID。
            (The ID of the Google Drive file to download.)

        Returns
        -------
        pathlib.Path
            下载文件保存的本地路径对象。
            (A pathlib.Path object of the local path where the file was saved.)
        """
        creds = self._get_drive_credentials()
        drive_service = self._get_drive_service(creds)

        print(f"[DRIVE DOWNLOAD] Fetching metadata for Drive File ID: {file_id}")
        try:
            metadata = drive_service.files().get(fileId=file_id, fields="name").execute() # type: ignore
        except Exception as e:
            print(f"[DRIVE DOWNLOAD ERROR] Failed to get file metadata for ID '{file_id}': {e}")
            raise
            
        filename = metadata.get("name", f"downloaded_file_{file_id}.csv") # Default filename if name not in metadata
        dest_path = self.download_dir / filename
        print(f"[DRIVE DOWNLOAD] Preparing to download '{filename}' to '{dest_path.resolve()}'")

        request = drive_service.files().get_media(fileId=file_id) # type: ignore
        
        try:
            with io.FileIO(dest_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if status:
                        print(f"Downloading {filename}: {int(status.progress()*100)}%", end="\r", flush=True)
            print(f"\n[DRIVE DOWNLOAD] Successfully saved '{filename}' to {dest_path.resolve()}")
        except Exception as e:
            print(f"\n[DRIVE DOWNLOAD ERROR] Failed to download file '{filename}' (ID: {file_id}): {e}")
            # Clean up partially downloaded file if an error occurs
            if dest_path.exists():
                try:
                    dest_path.unlink()
                    print(f"[DRIVE DOWNLOAD] Cleaned up partially downloaded file: {dest_path.resolve()}")
                except OSError as oe:
                    print(f"[DRIVE DOWNLOAD ERROR] Could not clean up partial file {dest_path.resolve()}: {oe}")
            raise
        return dest_path

    # ------------------------------------------------------------------
    # OAuth helper (OAuth Helper Methods)
    # ------------------------------------------------------------------
    def _get_drive_credentials(self) -> Credentials:

        if self._creds and self._creds.valid:
            print("[AUTH] Using existing valid credentials.")
            return self._creds

        token_path = self.auth_dir / TOKEN_FILENAME
        secret_files = list(self.auth_dir.glob(CLIENT_SECRET_GLOB))

        if not secret_files:
            raise FileNotFoundError(
                f"No client secret file matching '{CLIENT_SECRET_GLOB}' found in auth directory: {self.auth_dir.resolve()}\n"
                "Please download your 'client_secret.json' from Google Cloud Console (OAuth 2.0 Client IDs section) "
                "and place it in the auth directory."
            )
        secret_path = secret_files[0] # Use the first one found
        print(f"[AUTH] Using client secret file: {secret_path.resolve()}")
        print(f"[AUTH] Expected token file path: {token_path.resolve()}")

        creds: Optional[Credentials] = None
        if token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
                print("[AUTH] Loaded credentials from token file.")
            except Exception as e:
                print(f"[AUTH WARN] Could not load token file '{token_path.resolve()}': {e}. Will attempt to re-authenticate.")
                creds = None # Invalidate creds to trigger re-auth or refresh

        if creds and creds.valid: # Check again after loading
             self._creds = creds
             return creds

        if creds and creds.expired and creds.refresh_token:
            print("[AUTH] Credentials expired, attempting to refresh...")
            try:
                creds.refresh(GoogleAuthRequest())
                print("[AUTH] Credentials refreshed successfully.")
            except Exception as e:
                print(f"[AUTH WARN] Failed to refresh credentials: {e}. Need to re-authenticate.")
                creds = None # Force re-authentication by setting creds to None

        if not creds: # This means either token didn't exist, was invalid, or refresh failed
            print("[AUTH] No valid credentials. Starting new OAuth2 authentication flow...")
            print(f"[AUTH] Please follow the instructions in your browser to authorize the application.")
            flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
            # run_local_server will attempt to open a browser for user authentication.
            # It will start a local webserver to receive the authorization code.
            creds = flow.run_local_server(port=0) # port=0 lets the OS pick an available port
            print("[AUTH] Authentication successful.")
        
        # Save the credentials for the next run
        try:
            token_path.write_text(creds.to_json()) # type: ignore
            print(f"[AUTH] Credentials saved to: {token_path.resolve()}")
        except Exception as e:
            # This is not fatal for the current run, but will require re-auth next time.
            print(f"[AUTH WARN] Failed to save token to '{token_path.resolve()}': {e}")

        self._creds = creds
        return creds # type: ignore

    def _get_drive_service(self, creds: Credentials) -> Any: # Actually returns googleapiclient.discovery.Resource
        """
        获取Google Drive API服务客户端。
        (Gets the Google Drive API service client.)

        Parameters
        ----------
        creds : Credentials
            用于认证的Google API凭证。
            (Google API credentials for authentication.)

        Returns
        -------
        Any (googleapiclient.discovery.Resource)
            Google Drive API服务客户端实例。
            (An instance of the Google Drive API service client.)
        """
        if self._drive_service is None:
            print("[DRIVE SERVICE] Building Google Drive API service client (v3)...")
            self._drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
            print("[DRIVE SERVICE] Google Drive API service client built.")
        return self._drive_service

    # ------------------------------------------------------------------
    # 工具 (Utility Methods)
    # ------------------------------------------------------------------
    @staticmethod
    def _load_yaml(path: str | os.PathLike) -> Dict[str, Any]:

        resolved_path = pathlib.Path(path).resolve()
        print(f"[CONFIG LOAD] Attempting to load YAML configuration from: {resolved_path}")
        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if not isinstance(data, dict):
                raise ValueError(f"Configuration file '{resolved_path}' did not parse into a dictionary.")
            print(f"[CONFIG LOAD] Successfully loaded YAML configuration.")
            return data
        except FileNotFoundError:
            print(f"[CONFIG LOAD ERROR] Configuration file not found at '{resolved_path}'.")
            raise
        except yaml.YAMLError as e:
            print(f"[CONFIG LOAD ERROR] Error parsing YAML configuration file '{resolved_path}': {e}")
            raise ValueError(f"Error parsing YAML configuration file {resolved_path}: {e}")


# ----------------------------------------------------------------------
# CLI (Command Line Interface) - 主执行块 (Main execution block)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"--- RealTimeDataLoader Script ---")
    
    loader_instance: Optional[RealTimeDataLoader] = None # For access in except blocks if needed
    try:
        # 初始化加载器，它将使用类定义中设置的默认 profile 和 config_path
        # (Initialize the loader, it will use the default profile and config_path set in the class definition)
        loader_instance = RealTimeDataLoader() 
        
        # 执行核心功能：获取文件
        # (Execute the core functionality: fetch the file)
        downloaded_file_path_str = loader_instance.fetch()
        
        print("---------------------------------")
        print(f"[SUCCESS] Script finished. File downloaded to: {downloaded_file_path_str}")
        print("---------------------------------")

    except FileNotFoundError as e:
        print(f"[FATAL ERROR] A required file was not found: {e}")
        if DEFAULT_CONFIG_PATH and not DEFAULT_CONFIG_PATH.exists():
             print(f"  Cause: The main configuration file '{DEFAULT_CONFIG_PATH.resolve()}' does not exist.")
        if loader_instance and loader_instance.auth_dir:
            if not list(loader_instance.auth_dir.glob(CLIENT_SECRET_GLOB)):
                 print(f"  Cause: Client secret file (e.g., '{CLIENT_SECRET_GLOB}') not found in auth directory: {loader_instance.auth_dir.resolve()}")
        elif not DEFAULT_CONFIG_PATH.exists(): # If loader_instance failed to init due to missing config
             pass # Already covered by the check above
        else:
            # This case might occur if auth_dir itself is not found due to some other issue
            # or if the FileNotFoundError was raised from _download_from_drive for the target file (less likely to be the root cause here)
            print(f"  Please check paths for configuration, client secrets, or other essential files.")

    except KeyError as e:
        # 通常是 profile 名称在 config.yaml 中找不到
        # (Usually means the profile name was not found in config.yaml)
        print(f"[FATAL ERROR] Configuration key error: {e}")
        if DEFAULT_PROFILE_NAME and DEFAULT_CONFIG_PATH:
            print(f"  Cause: The profile '{DEFAULT_PROFILE_NAME}' might be missing or misnamed in '{DEFAULT_CONFIG_PATH.resolve()}',")
            print(f"  or a required key within the profile is missing.")
            print(f"  Please ensure the profile exists and contains all necessary keys (e.g., 'server_url', 'token_header_value').")

    except requests.exceptions.RequestException as e:
        # 所有 requests 库可能抛出的网络相关异常的基类
        # (Base class for all network-related exceptions that the requests library might throw)
        print(f"[FATAL ERROR] Network request failed: {e}")
        if loader_instance and hasattr(loader_instance, 'server_url'):
             print(f"  Check your network connection and the server URL: {loader_instance.server_url}")
        else:
             print(f"  Check your network connection and the server URL specified in the configuration file.")
    
    except ValueError as e:
        # 例如，服务器响应不是有效的JSON，或者缺少 'drive_file_id'
        # (For example, server response is not valid JSON, or 'drive_file_id' is missing)
        print(f"[FATAL ERROR] Value error encountered: {e}")
        print(f"  This could be due to an unexpected server response or an issue with data parsing.")

    except Exception as e:
        # 捕获所有其他未预料到的异常
        # (Catch all other unexpected exceptions)
        import traceback
        print(f"[FATAL ERROR] An unexpected error occurred: {e.__class__.__name__} - {e}")
        print("---------------- Full Traceback ----------------")
        traceback.print_exc()
        print("------------------------------------------------")

