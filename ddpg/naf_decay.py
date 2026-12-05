"""NAF with linear learning-rate decay, retaining the fixed-rate agent math."""
import csv
from pathlib import Path

import numpy as np
import torch

from .naf import NAF, NAFConfig


class NAFLinearDecay(NAF):
    def __init__(self,*args,final_learning_rate=.01,total_updates=19000,**kwargs):
        super().__init__(*args,**kwargs)
        self.initial_learning_rate=self.config.learning_rate
        if not np.isfinite(final_learning_rate) or not 0<final_learning_rate<=self.initial_learning_rate or total_updates<2:
            raise ValueError("Expected positive decaying rates and at least two updates")
        self.final_learning_rate=float(final_learning_rate)
        self.total_updates=int(total_updates)
        self.completed_updates=0
        self.learning_rate_history=[]
        self._history_start=0
        self._flushed={}

    def learning_rate_at(self,index):
        """Zero-based optimizer update: first=start, last=final; clamp thereafter."""
        fraction=min(max(index,0),self.total_updates-1)/(self.total_updates-1)
        return self.initial_learning_rate+(self.final_learning_rate-self.initial_learning_rate)*fraction

    def update(self):
        rate=self.learning_rate_at(self.completed_updates)
        for group in self.optimizer.param_groups:group['lr']=rate
        losses=super().update()
        self.completed_updates+=1
        self.learning_rate_history.append(rate)
        return losses

    def save(self,path):
        torch.save(dict(algorithm="naf",config=vars(self.config),obs_dim=self.obs_dim,
            low=self.low.tolist(),high=self.high.tolist(),network=self.network.state_dict(),
            target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),
            learning_rate_schedule=dict(kind="linear",initial=self.initial_learning_rate,
                final=self.final_learning_rate,total_updates=self.total_updates,completed_updates=self.completed_updates)),path)
        folder=Path(path).parent
        log=folder/'learning-rates.csv'
        start=self._flushed.get(folder,0)
        if folder not in self._flushed and self._history_start==0 and log.exists():
            raise FileExistsError("Refusing to overwrite an existing learning-rate log")
        with log.open('a',newline='') as file:
            writer=csv.writer(file)
            if folder not in self._flushed and not self._history_start:writer.writerow(['update','learning_rate'])
            writer.writerows((self._history_start+i+1,rate) for i,rate in enumerate(self.learning_rate_history[start:],start))
        self._flushed[folder]=len(self.learning_rate_history)

    @classmethod
    def load(cls,path,device='cpu'):
        state=torch.load(path,map_location=device,weights_only=True)
        schedule=state['learning_rate_schedule']
        if schedule['kind']!='linear':raise ValueError('Expected linear schedule checkpoint')
        agent=cls(state['obs_dim'],state['low'],state['high'],NAFConfig(**state['config']),
            device=device,final_learning_rate=schedule['final'],total_updates=schedule['total_updates'])
        for name in ('network','target','optimizer'):getattr(agent,name).load_state_dict(state[name])
        agent.completed_updates=schedule['completed_updates']
        agent._history_start=agent.completed_updates
        return agent
