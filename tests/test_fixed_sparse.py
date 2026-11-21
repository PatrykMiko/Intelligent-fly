import pytest
import torch
from graphs import make_random_layered
from models.rate import RateModel, _FixedSparseMM


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('reset',[True,False])
def test_fixed_csr_matches_coo_forward_all_gradients_and_update(device,reset):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.manual_seed(712)
    graph=make_random_layered(seed=5,n_input=3,n_sensor=3,n_hidden=9,n_hidden_layers=1,motor_per_leg=2,p_ff=.8,p_rec=.2,p_fb=.4)
    a=RateModel(graph,reset_each_step=reset,inner_steps=5).to(device)
    b=RateModel(graph,reset_each_step=reset,inner_steps=5,sparse_backend='fixed_csr').to(device)
    b.load_state_dict(a.state_dict())
    x=torch.randn(3,4,64,device=device);state=torch.randn(3,4,6,device=device);target=torch.randn(3,4,6,device=device)
    xa=x.clone().requires_grad_();xb=x.clone().requires_grad_()
    la=state.clone().requires_grad_();lb=state.clone().requires_grad_()
    ya=a(xa,la);yb=b(xb,lb)
    torch.testing.assert_close(ya,yb,rtol=2e-5,atol=2e-6)
    ((ya-target)**2).mean().backward();((yb-target)**2).mean().backward()
    torch.testing.assert_close(xa.grad,xb.grad,rtol=1e-4,atol=2e-6)
    torch.testing.assert_close(la.grad,lb.grad,rtol=1e-4,atol=2e-6)
    for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=2e-6,msg=name)
    oa=torch.optim.AdamW(a.parameters(),lr=.003);ob=torch.optim.AdamW(b.parameters(),lr=.003)
    oa.step();ob.step()
    torch.testing.assert_close(a(x,state),b(x,state),rtol=2e-4,atol=2e-5)
    assert 'W' not in b.state_dict() and 'W_T' not in b.state_dict()


def test_fixed_sparse_double_precision_gradcheck():
    w=torch.tensor([[0.,1.,-2.],[3.,0.,0.],[0.,4.,0.]],dtype=torch.float64)
    x=torch.randn(3,2,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda z:_FixedSparseMM.apply(w.to_sparse_csr(),w.T.to_sparse_csr(),z),(x,))
