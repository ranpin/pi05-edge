import pathlib
import shutil

p = pathlib.Path("eval_libero_bridge.py")
src = p.read_text()
if "KEEPALIVE" in src:
    print("already patched")
    raise SystemExit

# 1) 插入 KeepAlive 线程类（放在 imports 之后的全局区，找 SystemExit 之后不现实；插在函数定义前）
anchor_cls = "def _websocket_client_policy"
assert src.count(anchor_cls) >= 0

# 用文件中的第一个 "def " 顶层函数前插入类
import re
m = re.search(r"^def ", src, re.M)
assert m is not None
klass = '''
class _KeepAlive:
    """空闲时以哑推理维持 GPU boost（仅 KEEPALIVE=1 时启动）。"""

    def __init__(self, client, element_provider, period=0.20):
        self.client = client
        self.element_provider = element_provider
        self.lock = threading.Lock()
        self.period = period
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.is_set():
            el = self.element_provider()
            if el is not None and self.lock.acquire(blocking=False):
                try:
                    if self.stop.is_set():
                        return
                    self.client.infer(el)
                except Exception:
                    pass
                finally:
                    self.lock.release()
            time.sleep(self.period)

    def start(self):
        self.thread.start()

    def shutdown(self):
        self.stop.set()


'''
src = src[:m.start()] + klass + src[m.start():]

# 2) 在 client 创建后按 env 启动 keepalive（用闭包捕获最近 element）
old_client = 'client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)'
assert src.count(old_client) == 1
new_client = old_client + '''
    _ka_state = {"el": None}
    _keepalive = None
    if os.environ.get("KEEPALIVE") == "1":
        _keepalive = _KeepAlive(client, lambda: _ka_state["el"])
        _keepalive.start()
        logging.info("keep-alive enabled (period 200ms)")'''
src = src.replace(old_client, new_client)

# 3) 每步记录 element 并加锁保护真实查询
old_pref = "                    if args.prefetch:\n                        prefetcher.update_obs(element)"
assert src.count(old_pref) == 1
new_pref = '                    _ka_state["el"] = element\n' + old_pref
src = src.replace(old_pref, new_pref)

old_infer = """                            t0 = time.perf_counter()
                            result = client.infer(element)"""
assert src.count(old_infer) == 1
new_infer = """                            t0 = time.perf_counter()
                            if _keepalive is not None:
                                with _keepalive.lock:
                                    result = client.infer(element)
                            else:
                                result = client.infer(element)"""
src = src.replace(old_infer, new_infer)

p.with_suffix(".py.bak2").write_text(p.read_text())
p.write_text(src)
print("keepalive patched")
