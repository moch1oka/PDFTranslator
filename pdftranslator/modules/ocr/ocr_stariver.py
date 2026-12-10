# Ported from BallonsTranslator (GPL-3.0) modules/ocr/ocr_stariver.py.
import numpy as np
import json
import cv2
import requests
import base64
from typing import List

from .base import register_OCR, OCRBase, TextBlock
from .base import LOGGER
create_info_dialog = lambda msg, *a, **k: LOGGER.info(msg)
create_error_dialog = lambda e, msg="", *a, **k: LOGGER.error(f"{msg}: {e}")


@register_OCR('stariver_ocr')
class OCRStariver(OCRBase):
    params = {
        'User': "填入你的用户名",
        'Password': "填入你的密码。请注意，密码会明文保存，请勿在公共电脑上使用",
        "refine":{
            'type': 'checkbox',
            'value': True,
            'display_name': 'Refine'
        },
        "filtrate":{
            'type': 'checkbox',
            'value': True,
            'display_name': 'Filtrate'
        },
        "disable_skip_area":{
            'type': 'checkbox',
            'value': True,
            'display_name': 'Disable Skip Area'
        },
        "detect_scale": {
            'value': "3",
            'display_name': 'Detect Scale'
        },
        "merge_threshold": {
            'value': "2",
            'display_name': 'Merge Threshold'
        },
        "force_expand":{
            'type': 'checkbox',
            'value': False,
            'description': '是否强制扩展图片像素，会导致识别速度下降',
            'display_name': 'Force Expand'
        },
        "low_accuracy_mode":{
            'type': 'checkbox',
            'value': False,
            'display_name': 'Low Accuracy Mode',
        },
        'update_token_btn': {
            'type': 'pushbtn',
            'value': '',
            'description': '删除旧 Token 并重新申请',
            'display_name': '更新 Token'
        },
        'description': '星河云(团子翻译器) OCR API'
    }

    @property
    def User(self):
        return self.get_param_value('User')
    
    @property
    def Password(self):
        return self.get_param_value('Password')
    
    @property
    def expand_ratio(self):
        return float(self.params['expand_ratio'])
    
    @property
    def refine(self):
        return self.get_param_value('refine')
     
    @property
    def filtrate(self):
        return self.get_param_value('filtrate')

    @property
    def disable_skip_area(self):
        return self.get_param_value('disable_skip_area')

    @property
    def detect_scale(self):
        return int(self.get_param_value('detect_scale'))
    
    @property
    def merge_threshold(self):
        return float(self.get_param_value('merge_threshold'))
    
    @property
    def force_expand(self):
        return self.get_param_value('force_expand')
    
    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.url = 'https://dl.ap-qz.starivercs.cn/v2/manga_trans/advanced/manga_ocr'
        self.debug = False
        self.token = ''
        self.token_obtained = False
        # 初始化时设置用户名和密码为空
        self.register_username = None
        self.register_password = None


    def get_token(self):
        response = requests.post('https://capiv1.ap-sh.starivercs.cn/OCR/Admin/Login', json={
            "User": self.User,
            "Password": self.Password
        }).json()
        if response.get('Status', -1) != "Success":
            from pdftranslator.modules.exceptions import ModuleRunError
            raise ModuleRunError(f'stariver_ocr: sign-in failed: {response.get("ErrorMsg", "")}')
        token = response.get('Token', '')
        if token != '':
            self.logger.info(f'登录成功，token前10位：{token[:10]}')

        return token

    def ocr_img(self, img: np.ndarray, **kwargs) -> str:
        user, pwd = (self.User or '').strip(), (self.Password or '').strip()
        if not user or not pwd or '填入你的用户名' in user or '填入你的密码' in pwd:
            from pdftranslator.modules.exceptions import ModuleRunError
            raise ModuleRunError('stariver_ocr needs a Stariver (starivercs.cn) account: set User and Password '
                                 'in the OCR settings.')
        self.update_token_if_needed() # 在向服务器发送请求前尝试更新 Token
        return self.ocr(img)

    def ocr(self, img: np.ndarray) -> str:
        
        payload = {
            "token": self.token,
            "mask": False,
            "refine": self.refine,
            "filtrate": self.filtrate,
            "disable_skip_area": self.disable_skip_area,
            "detect_scale": self.detect_scale,
            "merge_threshold": self.merge_threshold,
            "low_accuracy_mode": self.get_param_value('low_accuracy_mode'),
            "force_expand": self.force_expand
        }

        img_base64 = base64.b64encode(
            cv2.imencode('.jpg', img)[1]).decode('utf-8')
        payload["image"] = img_base64

        response = requests.post(self.url, data=json.dumps(payload))

        if response.status_code != 200:
            # BT printed this and wrote stariver_ocr_error.txt into the working directory
            try:
                msg = response.json().get('Message', '') or response.text[:300]
            except ValueError:
                msg = response.text[:300]
            from pdftranslator.modules.exceptions import ModuleRunError
            raise ModuleRunError(f'stariver_ocr: HTTP {response.status_code}: {msg}')

        response_data = response.json()['Data']

        if self.debug:
            self.logger.debug(f'stariver ocr response {response.json().get("RequestID", "")}: '
                              f'{json.dumps(response_data, ensure_ascii=False)[:2000]}')

        texts_list = ["".join(block.get('texts', '')).strip()
                      for block in response_data.get('text_block', [])]
        texts_str = "".join(texts_list).replace('<skip>', '')
        return texts_str

    def update_token_if_needed(self):
        token_updated = False
        if (self.User != self.register_username or 
            self.Password != self.register_password):
            if self.token_obtained == False:
                if "填入你的用户名" not in self.User and "填入你的密码。请注意，密码会明文保存，请勿在公共电脑上使用" not in self.Password:
                    if len(self.Password) > 7 and len(self.User) >= 1:
                        new_token = self.get_token()
                        if new_token:  # 确保新获取到有效token再更新信息
                            self.token = new_token
                            self.register_username = self.User
                            self.register_password = self.Password
                            self.token_obtained = True
                            self.logger.info("Token updated due to credential change.")
                            token_updated = True
        return token_updated

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)

        if param_key == 'update_token_btn':
            self.token_obtained = False  # 强制刷新token时，将标志位设置为False
            self.token = ''  # 强制刷新token时，将token置空
            self.register_username = None  # 强制刷新token时，将用户名置空
            self.register_password = None  # 强制刷新token时，将密码置空
            try:
                if self.update_token_if_needed():
                    create_info_dialog('Token 更新成功')
            except Exception as e:
                create_error_dialog(e, 'Token 更新失败', 'TokenUpdateFailed')