# Mask audit · A-0002 · decision 3/4

Người dùng: “Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.”

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
```

| Kiểm tra | Kết quả |
|---|---|
| Token chịu loss | 37 / 1194 (3,1%) |
| Tool result có bị tính loss không | Không |
| Prompt inference là prefix của text training | Có |
| Token supervised theo mode | decision: 37 · all-assistant: 106 · everything: 1194 |
| Lượt có prefix đúng khi render cả trajectory | 1/4 |

## Nhận xét của bạn

Ở dòng mẫu, loss chỉ áp dụng cho lệnh `assign_vehicle` cuối cùng và token kết thúc; system, lịch sử gọi tool cùng kết quả trả về đều là ngữ cảnh. Tool result là observation do môi trường cung cấp, nên tính loss lên đó sẽ dạy model tự sinh observation như thể chúng là câu trả lời của nó. Mode `everything` tính loss cả 1194 token, bao gồm prompt và tool result, khiến mục tiêu học sai contract. Kiểm tra cả trajectory chỉ có 1/4 lượt là prefix hợp lệ vì các lượt assistant ở giữa được render khác với prompt lúc inference; tách một quyết định thành một dòng giúp mỗi ví dụ huấn luyện khớp cách gọi model khi chạy thật.
