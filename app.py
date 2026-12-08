from __future__ import annotations
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from lottery.data import load_history, update_history
from lottery.engine import CONFIG, generate_ticket, number_table, walk_forward_backtest, tune_strategy
from lottery.prospective import advance_tracking

BG = "#0b1220"; PANEL = "#131f33"; FG = "#e8eef8"; MUTED = "#91a3bd"; ACCENT = "#55c2ff"

class LotteryApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lottery Intelligence · 彩票数据研究")
        self.geometry("1120x760")
        self.minsize(900, 620)
        self.configure(bg=BG)
        self.game = tk.StringVar(value="ssq")
        self.status = tk.StringVar(value="正在读取本地历史数据…")
        self.histories = {}
        self.model_params = {}
        self._style()
        self._build()
        self.reload()
        threading.Thread(target=self._auto_update, daemon=True).start()

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, font=("Microsoft YaHei UI", 10))
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Muted.TLabel", background=BG, foreground=MUTED)
        s.configure("Title.TLabel", background=BG, foreground=FG, font=("Microsoft YaHei UI", 22, "bold"))
        s.configure("Hero.TLabel", background=PANEL, foreground=ACCENT, font=("Microsoft YaHei UI", 25, "bold"))
        s.configure("TButton", padding=8, background="#203653", foreground=FG)
        s.map("TButton", background=[("active", "#2d527b")])
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", padding=(18, 10), background=PANEL, foreground=FG)
        s.map("TNotebook.Tab", background=[("selected", "#24466a")])
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=28)
        s.configure("Treeview.Heading", background="#203653", foreground=FG)

    def _build(self):
        top = ttk.Frame(self, padding=(22, 18)); top.pack(fill="x")
        ttk.Label(top, text="LOTTERY INTELLIGENCE", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="数据分析 · 历史回测 · 娱乐研究", style="Muted.TLabel").pack(side="left", padx=18, pady=(8,0))
        selector = ttk.Frame(self, padding=(22, 0, 22, 14)); selector.pack(fill="x")
        ttk.Label(selector, text="选择彩种：").pack(side="left")
        ttk.Radiobutton(selector, text="双色球", variable=self.game, value="ssq", command=self.refresh_views).pack(side="left", padx=8)
        ttk.Radiobutton(selector, text="大乐透", variable=self.game, value="dlt", command=self.refresh_views).pack(side="left", padx=8)
        ttk.Button(selector, text="立即更新历史数据", command=self.manual_update).pack(side="right")
        self.nb = ttk.Notebook(self); self.nb.pack(fill="both", expand=True, padx=20, pady=(0,12))
        self.home = ttk.Frame(self.nb, padding=18); self.stats = ttk.Frame(self.nb, padding=18)
        self.pick = ttk.Frame(self.nb, padding=18); self.backtest = ttk.Frame(self.nb, padding=18)
        self.nb.add(self.home, text="总览"); self.nb.add(self.stats, text="号码统计")
        self.nb.add(self.pick, text="智能选号"); self.nb.add(self.backtest, text="历史回测")
        self._home_ui(); self._stats_ui(); self._pick_ui(); self._backtest_ui()
        ttk.Label(self, textvariable=self.status, style="Muted.TLabel", padding=(22,5)).pack(fill="x")
        ttk.Label(self, text="提示：彩票开奖结果具有随机性，历史统计不能提高理论中奖概率。仅供娱乐研究。", style="Muted.TLabel", padding=(22,8)).pack(fill="x")

    def _home_ui(self):
        ttk.Label(self.home, text="数据概况", style="Title.TLabel").pack(anchor="w", pady=(0,14))
        cards = ttk.Frame(self.home); cards.pack(fill="x")
        self.count_label = ttk.Label(cards, text="—", style="Hero.TLabel"); self.count_label.pack(side="left", padx=(0,40))
        self.latest_label = ttk.Label(cards, text="最新期：—", font=("Microsoft YaHei UI", 14)); self.latest_label.pack(side="left", padx=12)
        self.date_label = ttk.Label(cards, text="开奖日期：—", style="Muted.TLabel"); self.date_label.pack(side="left", padx=12)
        ttk.Label(self.home, text="最近 20 期开奖号码", font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w", pady=(28,10))
        self.recent = tk.Text(self.home, height=18, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", font=("Consolas", 11), padx=12, pady=10)
        self.recent.pack(fill="both", expand=True)

    def _stats_ui(self):
        ttk.Label(self.stats, text="号码频次与遗漏", style="Title.TLabel").pack(anchor="w", pady=(0,12))
        self.stat_note = ttk.Label(self.stats, text="统计范围：全部历史数据", style="Muted.TLabel"); self.stat_note.pack(anchor="w", pady=(0,8))
        self.stat_tree = ttk.Treeview(self.stats, columns=("num","count","rate","gap"), show="headings", height=18)
        for col, title, width in [("num","号码",100),("count","出现次数",160),("rate","出现比例",180),("gap","当前遗漏期数",180)]:
            self.stat_tree.heading(col, text=title); self.stat_tree.column(col, width=width, anchor="center")
        self.stat_tree.pack(fill="both", expand=True)

    def _pick_ui(self):
        ttk.Label(self.pick, text="组合建议", style="Title.TLabel").pack(anchor="w", pady=(0,8))
        ttk.Label(self.pick, text="采用近 100 期频次平滑加权抽样；可重复生成不同组合。该方法仅为透明的统计启发式，不是预测模型。", style="Muted.TLabel", wraplength=900).pack(anchor="w", pady=(0,18))
        actions = ttk.Frame(self.pick); actions.pack(anchor="w")
        ttk.Button(actions, text="自我训练 / 优化参数", command=self.train_model).pack(side="left", padx=(0,10))
        ttk.Button(actions, text="生成一组号码", command=self.make_ticket).pack(side="left")
        self.ticket_front = ttk.Label(self.pick, text="前区：等待生成", style="Hero.TLabel"); self.ticket_front.pack(anchor="w", pady=(28,8))
        self.ticket_back = ttk.Label(self.pick, text="后区：等待生成", font=("Microsoft YaHei UI", 19, "bold")); self.ticket_back.pack(anchor="w", pady=8)
        self.ticket_info = ttk.Label(self.pick, text="", style="Muted.TLabel"); self.ticket_info.pack(anchor="w", pady=18)

    def _backtest_ui(self):
        ttk.Label(self.backtest, text="滚动历史回测", style="Title.TLabel").pack(anchor="w", pady=(0,8))
        ttk.Label(self.backtest, text="逐期只使用开奖前已知的历史数据生成组合，并与随机选号基线比较。回测结果不代表未来优势。", style="Muted.TLabel", wraplength=900).pack(anchor="w", pady=(0,16))
        ttk.Button(self.backtest, text="运行最近 200 期回测", command=self.run_backtest).pack(anchor="w")
        ttk.Button(self.backtest, text="启动 / 更新前瞻验证", command=self.run_prospective).pack(anchor="w", pady=(8,0))
        self.backtest_result = tk.Text(self.backtest, height=18, bg=PANEL, fg=FG, relief="flat", font=("Microsoft YaHei UI", 12), padx=14, pady=12)
        self.backtest_result.pack(fill="both", expand=True, pady=16)

    def reload(self):
        try:
            self.histories = {g: load_history(g) for g in ("ssq","dlt")}
            self.refresh_views()
        except Exception as e:
            self.status.set(f"读取数据失败：{e}")

    def refresh_views(self):
        history = self.histories.get(self.game.get(), [])
        if not history: return
        latest = history[-1]
        self.count_label.configure(text=f"{len(history):,} 期")
        self.latest_label.configure(text=f"最新期：{latest.issue}")
        self.date_label.configure(text=f"开奖日期：{latest.date or '原始数据未提供'}")
        self.recent.delete("1.0", "end")
        for d in reversed(history[-20:]):
            self.recent.insert("end", f"{d.issue:>8}  {d.date or '日期缺失':<10}  前区 {' '.join(f'{n:02d}' for n in d.front)}  后区 {' '.join(f'{n:02d}' for n in d.back)}\n")
        c = CONFIG[self.game.get()]
        for item in self.stat_tree.get_children(): self.stat_tree.delete(item)
        for row in number_table(history, c["front_max"], "front"):
            self.stat_tree.insert("", "end", values=(f'{row["number"]:02d}', row["count"], f'{row["rate"]:.1%}', row["gap"]))
        self.status.set(f"已加载 {len(history)} 期 {('双色球' if self.game.get()=='ssq' else '大乐透')} 历史数据")

    def make_ticket(self):
        h = self.histories.get(self.game.get(), [])
        if not h: return
        tune = self.model_params.get(self.game.get(), {"selected": {"window": 100, "alpha": 0.0}})
        selected = tune["selected"]
        t = generate_ticket(self.game.get(), h, alpha=selected["alpha"], window=selected["window"])
        self.ticket_front.configure(text="前区：" + "  ".join(f"{n:02d}" for n in t["front"]))
        self.ticket_back.configure(text="后区：" + "  ".join(f"{n:02d}" for n in t["back"]))
        m = t["metrics"]
        self.ticket_info.configure(text=f'{t["method"]}\n和值 {m["sum"]} · 奇偶 {m["odd"]}:{m["even"]} · 连号对数 {m["consecutive_pairs"]}')

    def train_model(self):
        h = self.histories.get(self.game.get(), [])
        try:
            result = tune_strategy(self.game.get(), h[-500:])
            self.model_params[self.game.get()] = result
            chosen = result['selected']
            messagebox.showinfo('参数训练完成',
                f'已比较 {result["candidates_tested"]} 组参数，验证 {result["validation_draws"]} 期。\\n'
                f'当前选择：窗口 {chosen["window"]} 期，α={chosen["alpha"]}。\\n\\n'
                f'{result["warning"]}')
            self.status.set(f'参数优化完成：{self.game.get().upper()} · {chosen["window"]}期 / α={chosen["alpha"]}')
        except Exception as e:
            messagebox.showerror('训练无法完成', str(e))

    def run_backtest(self):
        h = self.histories.get(self.game.get(), [])
        try:
            result = walk_forward_backtest(self.game.get(), h[-300:], window=100)
            text = (f'测试期数：{result["draws"]}（按时间顺序留出）\n'
                    f'每注平均前区命中：启发式 {result["model_front_avg"]:.3f}，随机基线 {result["random_front_avg"]:.3f}\n'
                    f'每注平均后区命中：启发式 {result["model_back_avg"]:.3f}，随机基线 {result["random_back_avg"]:.3f}\n'
                    f'前区全中次数：{result["model_exact_front"]}\n后区全中次数：{result["model_exact_back"]}\n\n'
                    '说明：这是单一启发式与随机基线的一次历史样本比较。样本波动很大，不能据此推断下一期，也不能保证优于随机选号。')
            self.backtest_result.delete("1.0","end"); self.backtest_result.insert("end",text)
        except Exception as e:
            messagebox.showerror("回测无法运行", str(e))

    def run_prospective(self):
        game = self.game.get()
        try:
            result = advance_tracking(game, self.histories.get(game, []))
            pending = result['pending']
            lines = []
            if pending:
                locked = pending['locked_parameters']
                lines.append(f"锁定训练参数：窗口 {locked['window']} 期 · α={locked['alpha']}")
                lines.append(f"预测锚点：{pending['anchor_issue']}（预测其后第一期开奖）")
                lines.append('训练策略前区：' + ' '.join(f'{n:02d}' for n in pending['model_ticket']['front']))
                lines.append('训练策略后区：' + ' '.join(f'{n:02d}' for n in pending['model_ticket']['back']))
                lines.append('随机基线前区：' + ' '.join(f'{n:02d}' for n in pending['random_ticket']['front']))
                lines.append('随机基线后区：' + ' '.join(f'{n:02d}' for n in pending['random_ticket']['back']))
            lines.append(f"已完成配对前瞻验证：{result['scored']} 期")
            if result['scored']:
                lines.append(f"前区平均命中：训练 {result['model_front_avg']:.4f}；随机 {result['random_front_avg']:.4f}；随机理论期望 {result['random_front_expected']:.4f}")
                lines.append(f"后区平均命中：训练 {result['model_back_avg']:.4f}；随机 {result['random_back_avg']:.4f}；随机理论期望 {result['random_back_expected']:.4f}")
            lines.append('两套号码在开奖前同时锁定；只比较实际开奖后的结果，不追溯修改参数。')
            lines.append('如两次更新间错过多期，只计入锚点后的第一期，不补造历史预测。')
            self.backtest_result.delete('1.0', 'end')
            self.backtest_result.insert('end', '\\n'.join(lines))
        except Exception as e:
            messagebox.showerror('前瞻验证失败', str(e))
    def _auto_update(self):
        result = update_history()
        self.after(0, lambda: self._finish_update(result, quiet=True))

    def manual_update(self):
        self.status.set("正在联网检查数据源…")
        threading.Thread(target=lambda: self._finish_update(update_history(), quiet=False), daemon=True).start()

    def _finish_update(self, result, quiet):
        self.reload()
        ok = [f"{k.upper()} {v.get('count')}期" for k,v in result.items() if v.get("ok")]
        bad = [f"{k.upper()}：{v.get('error')}" for k,v in result.items() if not v.get("ok")]
        msg = "更新成功：" + "；".join(ok) if ok else "联网更新未成功，继续使用已保存的历史数据。"
        self.status.set(msg)
        if bad and not quiet: messagebox.showwarning("数据更新提示", msg + "\n" + "\n".join(bad))
        elif ok and not quiet: messagebox.showinfo("更新完成", msg)

if __name__ == "__main__":
    LotteryApp().mainloop()
