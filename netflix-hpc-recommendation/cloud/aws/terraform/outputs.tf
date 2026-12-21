output "instance_id" {
  value = aws_instance.app.id
}

output "public_ip" {
  value = aws_instance.app.public_ip
}

output "app_url" {
  value = "http://${aws_instance.app.public_ip}:5000"
}

output "ssh_command" {
  value = "ssh ubuntu@${aws_instance.app.public_ip}"
}
