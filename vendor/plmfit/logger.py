import json
from pathlib import Path

import matplotlib.pyplot as plt


class Logger:
    def __init__(self, experiment_name, base_dir, log_to_server=False):
        if log_to_server:
            raise ValueError('Only local logging is supported')
        self.experiment_name = experiment_name
        self.base_dir = str(base_dir)
        self.current_global_rank = 0
        self.mute = False
        Path(base_dir).mkdir(parents=True, exist_ok=True)

    def log(self, text, **kwargs):
        if self.current_global_rank != 0 or self.mute:
            return
        with (Path(self.base_dir) / 'training.log').open('a', encoding='utf-8') as handle:
            handle.write(str(text) + '\n')

    def save_data(self, data, data_name):
        path = Path(self.base_dir) / (self.experiment_name + '_data.json')
        content = json.loads(path.read_text()) if path.exists() else {}
        if data_name in content and isinstance(data, dict):
            content[data_name].update(data)
        else:
            content[data_name] = data
        path.write_text(json.dumps(content, indent=2), encoding='utf-8')

    def save_plot(self, plot, plot_name):
        plot.savefig(Path(self.base_dir) / (self.experiment_name + '_' + plot_name + '.png'))
        plt.close(plot)
